# NC-018 目标管理与语义调度

`GoalManager.step` 在每个 10 Hz 导航边界读取实测位姿，处理已到达的回复，再推进现有导航会话。它按约 1 Hz 发出推理请求，同一时间只等一个请求。等待期间继续执行仍可用的目标，无目标时发零速。调用方负责异步提交推理，并用任务号、请求号和帧号交回结果。实际 Isaac 相机和 NaVILA 进程接线由 NC-019 完成。 [调度代码](../goal_manager.py)

首版把目标最小保持时间设为 1 秒。新旧地图目标相差不足 0.20 米或 15° 时保留旧目标。转向还没进入 5° 到达容差时，挡住会反转当前转向方向的目标。运动目标按接纳时的实测位姿换算，并经过 NC-017 检查。来回转向、8 厘米和 10° 的小更新均保留了原目标，58 厘米和 20° 的有效更新得到接纳。上述阈值用于首轮接入验证。

帧龄上限为 2 秒仿真时间和 3 秒单调时间，请求的回复期限为发出后 3 秒单调时间。旧任务、旧请求、错帧和重复回复被忽略。当前请求过期或返回无效动作时发零速。动态几何可拒绝新候选，也会触发对旧目标的重新检查。旧目标变得不安全或执行失败时，进入既有停车流程。外部停车优先处理，有效的模型停车可跳过最小保持时间。实测停车及是否到达任务终点由会话分别反馈。 [安全检查](NC-017-candidate-safety.md) · [停稳契约](NC-003-local-target-contract-v1.md)

## 验收

tiger12 的 tmux %7 使用 Isaac 环境 Python 3.11.18，运行全套集成测试，118 项通过。其中 13 项使用构造的相机帧、模型回复和机器人状态，驱动实际的 `PositionSession`，核对速度命令、同刻几何、预算持续累计和接受原因。外部停止用例在第 220 步发零速，第 221 步记到首次零速生效。超速段结束后，从第 241 步连续满足停稳条件，到第 340 步确认停稳。

首轮用例的小地图导致正常起点处于原有安全缓冲区。扩大构造地图后重跑通过，首轮日志保留。调度决策、导航命令和执行反馈保存在逐用例的 `trace-0.json`。 [最终回归日志](/pub/data/caohy/work/navila_camra_integration/NC-018.NBwfYd/pytest-2.log) · [目标更新记录](/pub/data/caohy/work/navila_camra_integration/NC-018.NBwfYd/traces-2/test_request_cadence_and_posit0/trace-0.json) · [挡路记录](/pub/data/caohy/work/navila_camra_integration/NC-018.NBwfYd/traces-2/test_obstacle_rejects_candidat0/trace-0.json) · [停车记录](/pub/data/caohy/work/navila_camra_integration/NC-018.NBwfYd/traces-2/test_external_stop_cancels_rep0/trace-0.json)
