# NC-003 局部动作和执行反馈契约 v1

适用范围为第一版 Isaac 接入。2026-11-25 用户确认首轮手工小试采用方案 A。

## 输入、目标与时序

| 环节 | 字段 | 规则 |
| --- | --- | --- |
| 模型请求 | `task_id`、`request_id`、`instruction`、`frames[]` | 每帧含 `frame_id`、`sim_tick`、`captured_monotonic_s` 与 RGB，按仿真时间升序，同一帧号仅一次。最新帧为本次决策的当前帧。手工请求可省略图像。 |
| 动作意图 | `task_id`、`request_id`、`frame_id`、`action` | 保留模型原文和请求关联。前进为 `forward` 加正数 `distance_m`，左、右转为 `turn_left` 或 `turn_right` 加正数 `angle_rad`，`stop` 无运动参数。 |
| 位姿 | `pose_tick`、`sampled_monotonic_s`、`x_m`、`y_m`、`yaw_rad` | 接纳候选的导航周期边界从已更新的仿真状态取一次位姿。RGB 保留拍摄时钟、对应仿真步及来源位姿，供调度检查延迟及运动。接受前确认同一任务、请求仍有效且位姿可用。 |
| 执行目标 | `goal_id`、`request_id`、`pose_tick`、`kind` 与目标值 | `position` 带地图 (x,y)，`heading` 带地图 yaw 及判定平移漂移的起点，`stop` 进入零速和停稳确认。地图目标在接纳时固定。 |
| 回执 | `task_id`、`request_id`、`goal_id`、`sim_tick`、`status`、`reason` | `accepted` 代表已接纳，`completed` 代表该局部动作完成。其余为 `rejected`、`failed`、`timed_out` 或 `superseded`。拒绝前可没有 `goal_id`。按动作记录位置误差、角误差、漂移、实际速度和完成时刻。 |

机身系 `+x` 向前，`+y` 向左。地图 `+z` 向上，左转为正，右转为负。前进使用 `body_to_world_point(yaw, x, y, distance_m, 0)`。转向对接纳时的 yaw 加或减动作角度，用 `wrap_angle` 处理跨界。闭环每次用实际位姿算误差。保留 `obs-v7` 和机身速度 `[vx, vy, wz]`。晚到的模型回复不得重复受理或刷新同一个已接纳目标。不同时间源仅分别比较。 [坐标工具](../../CaMRA/navigation/src/camra_navigation/frames.py#L72) · [位置观测](../../CaMRA/navigation/scripts/nav043_timeout.py#L16)

## 完成与异常处理

| 动作 | 完成条件 |
| --- | --- |
| 前进 | 实际机身原点到目标点的平面距离 ≤ 0.05 m。达到该条件后反馈位置段完成，整趟成功按任务终点另判。 |
| 转向 | 实际最短角误差绝对值 ≤ 5°（精确值 π/36 rad），实际偏航角速度绝对值 ≤ 0.10 rad/s。转向段相对起点的最大平面漂移 ≤ 0.10 m，每个物理步均检查旋转扫掠和安全事件。 |
| 停止 | 发零速度。实测平面速度模长 ≤ 0.05 m/s、实际偏航角速度绝对值 ≤ 0.10 rad/s，同时连续满足 0.50 秒才反馈停稳。按 200 Hz 计量为零速生效后的 100 个连续合格物理步，任一步超限则连续计数清零。 |

缺参数、含混、单位错误、非有限值、越界值、过期帧、旧任务回复和几何不可行分别记录原因。接线从无效输入不生成新运动目标。有效停车优先于普通目标更新，失效输入和安全异常交给保守的停车处理。拒绝、执行失败、超时和被后续目标替换均有明确回执。转向使用角进展，平移停滞判定适用于位置段。NC-017/018 补充候选的几何可行性与刷新策略，NC-004 约定时间和预算计算。 [现有终止规则](../../CaMRA/navigation/scripts/nav043_measured_budget.py#L54)

## 换算例子

接纳时机身位于地图 `(2, 3) m`，面朝地图 `+y`，即航向 `π/2 rad`。

| 原动作 | 结构化动作 | 执行目标 |
| --- | --- | --- |
| 前进 25 厘米 | `forward, 0.25 m` | `position, (2, 3.25) m` |
| 前进 50 厘米 | `forward, 0.50 m` | `position, (2, 3.50) m` |
| 前进 75 厘米 | `forward, 0.75 m` | `position, (2, 3.75) m` |
| 左转 30 度 | `turn_left, π/6 rad` | `heading, 2π/3 rad` |
| 右转 30 度 | `turn_right, π/6 rad` | `heading, π/3 rad` |
| 停止 | `stop` | 零速度并确认实际停稳 |

## 验收范围

旧位置任务使用 0.50 米半径、无航向要求、无速度及停稳要求。底层已有低速起步死区，历史停车漂移指标测的是零速度命令后 2 秒的位移。它与本任务要验证的停稳速度和持续时长含义不同。 [冻结目标条件](../../CaMRA/navigation/config/navigation_contract_terminal_tail_v1.json#L156) · [底层停车定义](../../CaMRA/locomotion/docs/eval_protocol.json#L111) · [低速边界](../../CaMRA/locomotion/README.md#L44)

方案 A 用于 NC-012 手工小试。25 厘米请求的起点误差为 0.25 m，超过 0.05 m，因此起点判为未完成。实测精度由后续小试检验，正式实验评分由 NC-024 登记。
