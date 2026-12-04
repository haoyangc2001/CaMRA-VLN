# NC-017 候选目标检查

在 10 Hz 导航边界，将同一物理步的实测位姿、地图障碍、剩余时间及有符号预算传给 `PositionSession.check_candidate`。需要当场接纳时调用 `accept_candidate`，它在同一仿真步内检查并交给已有的位置、转向或停车入口。判定记录物理步号、几何 SHA-256、预算余量和原因。 [候选判定](../candidate_safety.py) · [会话入口](../position_navigation.py)

位置目标先核对地图边界、障碍实体及足迹加 δ 的缓冲区。直通则检查直线，否则搜索网格路径并复查连续线段和扫掠。转向检查冻结足迹转过的范围，也检查起点是否进入缓冲区。找不到经核验的路径时返回 `no_connected_path`。停车可在缓冲区内接管，实际停稳由现有控制和计量逻辑确认。

参考时间和参考能耗来自既有路线可行性工具及冻结功率模型。参考路线超出时限时拒绝，实际完成时间仍由执行测量。预算用尽或参考花费超过余额时单独标记，沿用 NC-004 的软预算规则。网格可能拒绝窄通道，参考路线结果仅用于当前地图的候选筛查。 [计时和预算契约](NC-004-task-accounting-v1.md)

动态障碍使用已登记的单环境、直立运动学方箱。调用方在导航边界布置方箱，方箱在本周期的物理步内保持固定。适配器直接读取 PhysX 位姿并换算到地图坐标，在生成观测和推进记账前同步几何。已冻结的墙和静态岛仍由注册地图提供。 [Isaac 读回](../isaac_obstacles.py)

## 验收

105 项集成测试通过，覆盖正常目标、可绕行障碍、障碍内、缓冲区内、越界、通道阻断、转向扫掠、过期快照及剩余时限和预算。

Isaac 在同一条冻结走廊移动 0.20 × 7.60 × 0.50 米挡板，用同一地图目标测试。物理步 0、20、40、60 的结果依次为放行、无连通路径、再次放行、起点不安全。挡板移入后的观测出现了障碍，移开后消失。靠近 Go2 的挡板在物理步 61 触发缓冲区记录，无碰撞。停稳确认在第 180 步，机械功在线与复算均为 0.11775467064706018 J。

运行证据位于 `/pub/data/caohy/work/navila_camra_integration/NC-017.7AS1eW/`。最终 Isaac 探针用 `-B -u -m NaVILA_CaMRA.integration.tests.probe_candidate_isaac <新目录> --device cpu` 运行。部署环境沿用 NC-014，主机 tiger12，tmux %13，cwd 为系统根目录，解释器为 `/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python`（3.11.18）。逐阶段证据见 `isaac-2/candidate/full/candidate_audit.json`，CPU 回归见 `pytest-3.log`。 [探针源码](../tests/probe_candidate_isaac.py)
