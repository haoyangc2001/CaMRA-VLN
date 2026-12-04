# NC-025 正式图文仿真运行记录

2026 年 11 月 27 日在 tiger12 按 NC-024 v1 的顺序串行执行六个登记槽位，每槽一次。三对回合共用已冻结的场景、种子 100、NaVILA、CaMRA 和 Go2 控制器。表中能耗是整轮累计正关节机械功，预算与扣账均来自各回合原始记录。 [登记与评分](NC-024-formal-simulation-v1.md) · [运行登记](/pub/data/caohy/work/navila_camra_integration/NC-025-formal-v1/registration.json) · [逐轮证据索引](/pub/data/caohy/work/navila_camra_integration/NC-025-formal-v1/index-verified.json)

| 回合 | 初始预算 J | 实测机械功 J | 超支 J | 仿真时间 s | 终点误差 m | 回合结果 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 起步可见，固定 | 340.383 | 309.864 | 0 | 30.0 | 8.001 | 超时 |
| 起步可见，搜索 | 305.990 | 321.049 | 15.059 | 30.0 | 7.750 | 超时 |
| 转向后可见，搜索 | 287.198 | 307.443 | 20.245 | 30.0 | 7.090 | 超时 |
| 转向后可见，固定 | 340.383 | 319.123 | 0 | 30.0 | 7.548 | 超时 |
| 途中被挡，固定 | 340.383 | 98.808 | 0 | 15.2 | 1.455 | 前进停滞后停稳 |
| 途中被挡，搜索 | 299.253 | 101.992 | 0 | 15.9 | 1.428 | 前进停滞后停稳 |

搜索组都使用了二分给出的可行上端点作为初始预算。固定和搜索组的场景成功率均为 0/3，预算内安全成功率也均为 0/3。六轮无碰撞、跌倒或越界记录。挡板两轮均在第 200 物理步插入，后续候选检查使用读回后的几何。两轮分别在第 1064 和 1060 步进入缓冲区，随后由局部前进停滞触发系统停车，在第 3032 和 3175 步停稳。六轮均无来自 NaVILA 的有效停令。双成功配对为 0/3，本轮没有可用于比较成功任务耗能的配对。

## 原始证据与交接

运行使用提交 `1bcfe784855ecf6fed66071b62556ba46a83e446`，在 tiger12 的 tmux `%4` 从 `/pub/data/caohy/repositories/Paper/NaVILA_CaMRA` 启动，使用登记的 Python 3.11.18 解释器和双 GPU。每轮目录保存命令、场景散列、标准输出、标准错误和进程退出码。`attempt-001/semantic/full` 保存预算决策、帧、请求及回复、目标与反馈、实际位姿、逐步安全事件和关节能耗。六轮进程退出码均为 0，任务结果按各轮 `result.json` 和逐步证据判定。 [启动脚本](/pub/data/caohy/work/navila_camra_integration/NC-025-run-v1.py) · [批次日志](/pub/data/caohy/work/navila_camra_integration/NC-025-run-v1.log)

任务 25 的验收检查在 tmux `%7` 核对六槽的模型与场景身份、30220 个连续物理步、终点误差、时限、缓冲区、停稳和原始关节能耗。初版索引把两条系统停车误记成模型停令，已按事件来源校正到 `index-verified.json`，保留旧索引和仿真原件。任务 26 将从原始轨迹和几何等记录独立复算，补齐最小净空和正式汇总。 [验收脚本](/pub/data/caohy/work/navila_camra_integration/NC-025-audit-v1.py) · [验收日志](/pub/data/caohy/work/navila_camra_integration/NC-025-audit-verified.log)
