# Go2 上层导航

上层根据地图、目标、机器人状态和预算余额，每 0.1 秒输出机身系速度 `[vx, vy, yaw_rate]`。冻结的 Go2 v2 控制器以 50 Hz 跟踪速度，Isaac 以 200 Hz 推进物理并累计正关节机械功。

## 当前进度

计划 1.5.5 按闭环范围完成 **67/67**。两种冻结方法在 24 个无扰动和 120 个扰动回合中均无碰撞到达，固定回合已复现。实测机械功和超预算情况单独报告。两种方法各用一个冻结训练种子，节能优势需与其他算法在相同条件下对照。 [实施计划](../../../doc/plan/20261109_camra_navigation_implementation.json) · [最终验收](reports/final_acceptance.json) · [结果](docs/results_and_limitations.md)

## 代码与资料

| 目录 | 实际职责 |
| --- | --- |
| `src/camra_navigation/algorithm/` | 策略与两个价值网络、采样存储、共同停止时刻和 PPO 更新 |
| `src/camra_navigation/budget/` | 联合价值、预算候选查询和选择规则 |
| `src/camra_navigation/control/`、`envs/` | 速度指令接线、名义训练环境、Isaac 执行与子步计量 |
| `src/camra_navigation/maps/`、`evaluation/` | 地图、足迹与安全几何、评估指标 |
| `config/`、`scripts/`、`tests/` | 冻结契约与评估锁、训练和评估入口、接口与数值检查 |
| `reports/`、`delivery/`、`docs/` | 门禁及结果、复现清单、本地轨迹索引与实施交接 |

名义训练用冻结功率模型估算步成本。实际闭环使用仿真的关节力矩和角速度扣减预算余额。正式对照分共同起步预算和由各方法选择起步预算两套，两种方法使用相同 Go2 v2 和计量规则。 [算法说明](docs/algorithm_implementation.md) · [系统说明](../README.md)

## 查结果与复现

在 tiger12 从 `/pub/data/caohy/repositories/Paper/NaVILA_CaMRA` 启动，通过说明里的 `check` 核验冻结模型和原回合，通过 `audit` 复算已保存的单回合。正式批次、权重、资产和旧日志的存放位置见交接。 [复现说明](docs/reproduction.md) · [交接](docs/implementation_handoff.md) · [来源审计](reports/scope_and_provenance_audit.json)
