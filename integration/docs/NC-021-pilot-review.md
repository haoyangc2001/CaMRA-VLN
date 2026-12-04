# NC-021 图文闭环小批复核

复核 NC-020 的三次完整开发回合。按实测位姿积分平面轨迹，按每步的关节力矩与步后角速度重算正机械功。用实测速率和实际零速命令重判停稳，并按场景终点判据复查成功状态。 [原始回合索引](NC-020-small-batch.md) · [复算结果](/pub/data/caohy/work/navila_camra_integration/NC-021.IpRJSc/recomputed.json)

| 场景 | 平面轨迹长 | 终点距离 / 航向误差 | 停令至停稳 | 正机械功 / 余额 | 回合结果 |
| --- | ---: | ---: | ---: | ---: | --- |
| 起步可见 | 0.173 m | 1.611 m / 78.42° | 无停车事件 | 27.185 J / 314.525 J | 20 秒超时，18 个前进目标被拒 |
| 转向后可见 | 1.428 m | 1.027 m / 36.13° | 0.665 s | 60.075 J / 281.634 J | 局部前进停滞后停稳 |
| 途中被挡 | 1.312 m | 5.195 m / 68.83° | 0.810 s | 91.399 J / 250.310 J | 挡板缓冲触发目标拒绝，后续局部前进停滞后停稳 |

8520 个物理步对应 2130 次底层控制和 426 次导航更新。能耗复算与在线账本最大总差小于 (10^{-12}) J。两次停稳均由连续 100 个物理步满足零速、平移速度 ≤ 0.05 m/s 和转速 ≤ 0.10 rad/s 确认。三轮无碰撞、跌倒、越界、缓冲区进入及超支，模型停车指令为 0 次，场景成功为 0/3。 [记账和停稳契约](NC-004-task-accounting-v1.md)

三轮共核对 86 张快照、42 个模型回复及历史帧。挡板的 PhysX 位姿和第 2 帧对应回合第 200 步、适配器第 400 步。导航在该步更新几何散列，随后候选检查使用同一版几何。第 420 步的首个受阻候选超出挡板的安全边界 0.053 m，当时到侧墙仍有 0.206 m 安全余量。 [挡板读回](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/blocked-final/semantic/full/barrier.json)

| 场景 | 模型推理中位数 | 请求至处理的中位数 / 最大值 | 回合墙钟耗时 | 墙钟回复期限 |
| --- | ---: | ---: | ---: | ---: |
| 起步可见 | 0.654 s | 1.680 / 1.843 s | 346.3 s | 8 s |
| 转向后可见 | 1.342 s | 1.700 / 1.783 s | 172.3 s | 3 s |
| 途中被挡 | 0.654 s | 2.083 / 2.765 s | 276.3 s | 8 s |

请求至处理包含等待下一个导航边界。三次完整回合的调度为仿真 10 Hz，墙钟推进慢于实时。已保留两个回复过期停车回合，以及一次渲染设备切换后相机初始化失败。异步请求已在推进前发出，两次重跑使用原渲染卡和独立模型 GPU，将墙钟回复期限和帧年龄上限设为 8 秒。这组时延对应各自的运行配置，正式对照须统一登记运行配置。 [任务 19 发送顺序修正](NC-019-semantic-isaac.md) · [任务 20 执行记录](NC-020-small-batch.md)

## 正式仿真交接

- 接入接口沿用 RGB 帧与指令、任务号和请求号、有限动作解析、目标检查及速度桥接。使用官方 NaVILA `a8cheng/navila-llama3-8b-8f` 修订 `b2294e96581454468d6b94f38201f4f965ef48b7`、冻结 CaMRA `nav064_terminal_tail_v1_full_s0` 和 Go2 `camra_go2_velocity_it2999_v2`。三轮的 NaVILA 权重散列清单一致，启动记录中的冻结导航锁散列与仓库文件一致。 [模型记录](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/turn/semantic/full/inference/ready.json) · [冻结绑定](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/turn/STARTED.json)
- 记录字段沿用运行配置与散列、帧号及仿真和单调时间、请求与回复原文、目标取舍及同刻几何、速度读回、逐步位姿、停稳步、能耗与终止结果。整轮成败以 `result.json` 的顶层 `status` 和 `reason` 为准。系统完成故障停车时，内层 `task_state` 仍可能是 `running`，这是导航监视器的状态。正式汇总须保留原始字段。
- 旧 CaMRA 冻结基线使用地图目标和 0.50 m 到达半径。图文接入按登记终点核对 0.05 m、5° 和停稳。本次三轮来自同一个开发走廊，只支持链路复核。模型发出有效停车并在终点停稳、不同地图上的表现及实时性仍缺实跑证据。旧基线的到达率另按原分母引用。 [旧基线验收](../../CaMRA/navigation/reports/final_acceptance.json) · [旧基线判据](../../CaMRA/navigation/config/navigation_contract_terminal_tail_v1.json#L156)
- 任务 21 完成接口、模型身份和证据字段的复核。按既有计划，任务 22 和 23 核验预算用法，任务 24 预登记正式场景、统一运行条件及评分，任务 25 执行正式回合。小批的 0/3 原样保留。 [实施计划](../../../doc/plan/20261125_navila_camra_system_implementation.json)

复算在 tiger12 的 tmux `%7` 从 Paper 根目录执行，解释器为 `/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python`（3.11.18）。按任务 20 的 `PYTHONPATH` 加上 Paper 根目录后，以 NC-020 运行根目录作为复算脚本的唯一参数。 [复算脚本](/pub/data/caohy/work/navila_camra_integration/NC-021.IpRJSc/recompute.py) · [环境记录](/pub/data/caohy/work/navila_camra_integration/NC-021.IpRJSc/environment.log)
