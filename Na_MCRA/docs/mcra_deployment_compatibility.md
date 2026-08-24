# MCRA play/inference compatibility

The pre-deployment path was checked with the deterministic MCRA smoke
checkpoint `2026-08-21_21-51-13/model_0.pt`.

`scripts/play.py` successfully:

- restored the saved runner configuration and loaded `MCRAActorCritic`;
- created the 506-dimensional policy and 701-dimensional critic observations;
- created the 12-dimensional `joint_pos` action term;
- ran the continuous IsaacLab loop without dimension/device/action errors;
- exported `exported/policy.jit` (1,713,680 bytes).

The exported JIT policy was reloaded independently with a `[2, 506]` input and
returned finite `[2, 12]` outputs.

The fixed-budget inference smoke used the same observation manager, reset budget
initialization, action scale, delayed PD actuator, and simulation timing as
training. Over 48 steps and two environments it reported:

```text
configured_control_hz=50.0
env_step_latency_ms_mean=33.87
inference_latency_ms_mean=0.284
action_min=-0.9854
action_max=0.7872
action_abs_max=0.9854
done_rate=0
```

The environment-step wall time is a headless simulator throughput measurement,
not a claim about physical hardware timing. The configured control contract is
the 0.005 s physics step with decimation 4, i.e. 50 Hz policy/PD updates. No
real robot was operated.
