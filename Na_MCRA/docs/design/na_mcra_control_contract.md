# NaVILA-MCRA Low-Level Control Contract

This document freezes the Phase 1 control semantics used by the IsaacLab
implementation. It does not change the upper navigation or language interface.

## Control interface

| Field | Source and shape | dtype | Unit / range | Update | Actor or critic |
| --- | --- | --- | --- | --- | --- |
| `base_ang_vel` | robot state, `(3,)` | float32 | rad/s, existing NaVILA scale | every control step | actor + critic |
| `base_rpy` | robot state, `(3,)` | float32 | rad, existing noise and scale | every control step | actor + critic |
| `velocity_commands` | `base_velocity`, `(3,)` | float32 | m/s and rad/s | command manager update | actor + critic |
| `joint_pos` | relative joint state, `(12,)` | float32 | rad, existing scale | every control step | actor + critic |
| `joint_vel` | relative joint state, `(12,)` | float32 | rad/s, existing scale | every control step | actor + critic |
| `last_action` | previous normalized action, `(12,)` | float32 | normalized joint target | after each action | actor + critic |
| `height_map_lidar` | LiDAR ray heights, `(459,)` for Go2 vision | float32 | m, clipped to `[-10, 10]` | every control step | actor |
| `height_scan` | privileged base ray scan, `(651,)` | float32 | m, clipped to `[-1, 1]` | every control step | critic only |
| `z` | environment budget state, `(1,)` | float32 | normalized remaining cost budget `[0, 1]` | after cost calculation | actor + critic |
| `avoid` | persistent dangerous-state flag, `(1,)` | float32 | `0` or `1` | set on danger, cleared only by reset | actor + critic |

The actor concatenation preserves the existing order and appends `z, avoid`
at the end. With Go2 vision and no history this is `506` dimensions. The
history wrapper still appends the existing proprio history after the policy
observation; it does not duplicate `z` or `avoid`.

The critic keeps the privileged height scan and appends the same two MCRA
fields. With Go2 vision and no history this is `701` dimensions. No simulator
state unavailable on the real robot is added to the actor.

## MCRA signals

`cost_t` is a non-negative control-cost signal, separate from the original
locomotion reward. The initial normalized definition is

```text
cost_t = 0.35 * clip(mean(|tau * qdot|) / 40, 0, 1)
        + 0.25 * clip(mean((a_t - a_{t-1})^2), 0, 1)
        + 0.20 * clip(mean(qddot^2) / 100, 0, 1)
        + 0.20 * clip(||v_cmd - v_base||_2 / 2, 0, 1)
```

where `tau` is the applied actuator torque, `qdot` is joint velocity, and
`a` is the normalized 12-dimensional policy action. The coefficients and
normalizers are configuration values and may be calibrated from baseline
statistics without changing the meaning of cost. Cost is evaluated once per
IsaacLab control step and is clamped to `[0, 1]`.

The budget starts at `z=1.0` and is updated as
`z_next = clamp(z - cost_t, 0, 1)`. Budget exhaustion is logged and contributes
to the MCRA value targets; it is not by itself a simulator termination.

`reach_t` is a binary local-command reach signal. It is `1` only when the
planar velocity error is below `0.25 m/s`, yaw-rate error is below `0.25 rad/s`,
the base remains upright (`bad_orientation` is false), and no dangerous contact
is present for a configurable consecutive window of `5` control steps. LiDAR
proximity alone is not a dangerous state and is handled by the policy input.

`avoid` is set to `1` when any existing NaVILA dangerous termination is true:
base, hip, head, or calf illegal contact, or bad orientation. Once set, it
remains `1` until environment reset. This persistence is required by the
Reach-Avoid semantics and is distinct from the per-step termination flag.

## State transitions

| Event | `z` | `avoid` | `reach` | bootstrap |
| --- | --- | --- | --- | --- |
| reset | `1.0` | `0` | `0` | new episode |
| ordinary step | subtract non-negative cost | unchanged | current reach test | yes |
| dangerous step | subtract cost | set and keep `1` | `0` | no |
| Reach success | subtract cost | remains `0` | `1` | no for success target |
| timeout | subtract cost | unchanged | current test | yes, using timeout mask |

Danger termination, Reach success, and timeout are stored as separate rollout
flags. Timeout may bootstrap value functions; dangerous termination and Reach
success may not bootstrap from a new episode.

## Initial configuration location

The implementation stores these values in
`isaaclab_exts/omni.isaac.leggedloco/omni/isaac/leggedloco/config/mcra_cfg.py`:
`budget_init=1.0`, `budget_min=0.0`, `budget_max=1.0`,
`reach_vel_threshold=0.25`, `reach_yaw_threshold=0.25`,
`reach_window=5`, and the four cost weights `(0.35, 0.25, 0.20, 0.20)`.
They are calibration knobs only; changing them does not redefine the fields or
the reset/termination semantics above.
