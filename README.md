# NaVILA 与 CaMRA 集成

这里集中存放 NaVILA 和 CaMRA 源码。集成已按 Isaac 仿真范围结项，可运行 Go2 的手工动作、图文导航、语音导航和预算搜索。

| 想查什么 | 入口 |
| --- | --- |
| 运行系统、查版本和日志 | [整套仿真验收与复现](integration/docs/NC-034-system-acceptance.md) |
| 看起步可见红标的 144 回合对照 | [批量仿真结果与复算](integration/docs/NC-016-offline-results.md#起步可见地标批量仿真) |
| 查任务状态和工作记录 | [集成实施计划](../doc/plan/20261125_navila_camra_system_implementation.json) |
| 查毕业论文四套系统的实验接入与评分 | [Go2 整机对比实验](../benchmarks/go2_vln/README.md) |

```text
NaVILA_CaMRA/
├── NaVILA/            上游源码，根据画面和指令生成下一步动作
├── CaMRA/
│   ├── navigation/   避障、到达和预算决策
│   ├── locomotion/   Go2 速度跟踪和关节控制
│   └── calibration/  成本和安全距离校准
└── integration/      调用 NaVILA、解析动作并交给 CaMRA 执行
    ├── configs/      模型权重路径、相机、场景、预算和时限配置
    └── tests/        目标转换、停车和连续换目标检查
```

接入时，NaVILA 输出「前进 75 厘米」，由 `integration/` 根据 Go2 当下的位置和朝向换算目标坐标，再交给 CaMRA 绕障。纯转向以航向误差判定完成，停止动作触发停车。整趟任务共用预算和时限，换目标时延续余额及剩余时间。

`NaVILA/` 来自上游提交 `76b98f233dd0fff05dfcd69435eec6740febff9d`，由 `Paper` 直接跟踪。CaMRA 的固定回合核验从 `Paper/NaVILA_CaMRA` 启动，冻结清单中的 `CaMRA/...` 路径可直接使用。迁移前的工作记录可用 Git 提交 `13686cf` 查看原路径。 [NaVILA 上游](https://github.com/AnjieCheng/NaVILA) · [CaMRA 复现说明](CaMRA/navigation/docs/reproduction.md) · [学位论文实验草案](../manuscripts/thesis/experiments/README.md) · [NaVILA 论文](../manuscripts/thesis/references/NaVILA_arXiv_2412.04453v2.pdf)

2026-11-25 在 `tiger12.ios.ac.cn` 的 tmux `paper-system-review:migrate-check.0`（`%2`），从 `/pub/data/caohy/repositories/Paper/NaVILA_CaMRA` 使用 `/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python` 执行固定回合 `check` 和 `audit`，两项均退出 0。

同一窗格运行了 `nominal_math`、`map_feasibility`、`control_timing` 和 `cost_budget` 四个导航检查脚本，从 `CaMRA/calibration/` 运行的 248 项校准测试也全部通过。
