# CaMRA-VLN

CaMRA-VLN is a research implementation of language-guided navigation for the Unitree Go2 quadruped. It combines NaVILA, a vision-language navigation model, with calibrated minimum-cost reach-avoid (CaMRA) control. The integration has been evaluated in Isaac Sim and Isaac Lab.

## System Overview

The Vision-Language Planner (VLP) uses NaVILA to process camera observations and a navigation instruction and proposes the next action. The integration layer converts movement commands into local goals using the robot's current pose. The CaMRA Navigator then selects velocity commands to reach each goal while accounting for obstacles and a mechanical work budget. The Locomotion Controller (frozen Go2 v2) tracks the velocity commands. The integration layer handles turns and stop commands and carries the remaining budget and time across successive goals.

The simulation entry points support manual actions, navigation from text or transcribed speech, and fixed or searched initial budgets. The documented experiments measure energy use as positive joint mechanical work in joules.

## Repository Structure

| Directory | Contents |
| --- | --- |
| [`NaVILA/`](NaVILA/) | Upstream vision-language navigation model and inference code |
| [`CaMRA/navigation/`](CaMRA/navigation/) | Reach-avoid navigation policy, budget search, and simulation evaluation |
| [`CaMRA/locomotion/`](CaMRA/locomotion/) | Go2 velocity tracking and low-level controller configuration |
| [`CaMRA/calibration/`](CaMRA/calibration/) | Calibration of the cost and geometric safety margins |
| [`integration/`](integration/) | Action translation, simulation entry points, configurations, and tests |

## Reproducing the Simulation Experiments

Clone the repository to a directory named `CaMRA_VLN` to match the Python module paths used in the run commands.

```bash
git clone https://github.com/haoyangc2001/NaVILA_CaMRA.git CaMRA_VLN
cd CaMRA_VLN
```

The [simulation and reproduction guide](integration/docs/NC-034-system-acceptance.md) describes the validated configurations, commands, and evaluation criteria. The commands use paths from the original experiment environment. Set them to the locations of your Isaac environment, model weights, robot assets, and frozen controller and navigation bundles before running. The [runtime inventory](integration/docs/NC-002-runtime-inventory.md) identifies these dependencies, and the [CaMRA reproduction guide](CaMRA/navigation/docs/reproduction.md) covers the local navigation experiments.

The [batch evaluation report](integration/docs/NC-016-offline-results.md) documents 144 simulation episodes comparing two configurations across 72 scenarios with a red marker visible at the start.

## Upstream Code

The NaVILA source is based on [upstream commit `76b98f2`](https://github.com/AnjieCheng/NaVILA/tree/76b98f233dd0fff05dfcd69435eec6740febff9d). See the [NaVILA license](NaVILA/LICENSE) for the terms that apply to that component.
