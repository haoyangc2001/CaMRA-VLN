# Isaac 停车保护与终点收尾验证

以 NC-024 场景、冻结 CaMRA 和 Go2 v2、原终点 5 厘米和 5° 判据验证。开发小试按输入来源留存。 [正式仿真基线](NC-026-formal-recomputation.md)

| 试验 | 验证结果 |
| --- | --- |
| NC-035，挡板保护 | 回放固定组原模型动作，第 820 步拒绝新目标，第 960 步保护撤销旧目标，第 961 步归零，第 1219 步停稳。全程未进入缓冲区。最终距评分点 19.4 厘米，归为保护停车。 |
| NC-036，已知坐标与朝向 | 使用登记的坐标和朝向，最终误差 3.30 厘米、1.17°，18.7 仿真秒停稳。该回合使用当时的朝向收尾实现，后续视觉开发中继续调整了末段参数。 |
| NC-037，红标视觉收尾 | 前段回放 NC-025 的模型动作。使用本轮 RGB-D 和位姿估算红标前 0.50 米的停靠点，估计误差 1.23 毫米。第 700 步接管，第 3740 步确认停稳。最终误差 3.44 厘米、2.88°，全程无碰撞、跌倒、越界或缓冲区进入。 |

视觉估计使用登记的红色方块尺寸、高度范围及走廊正向。小试配置启用深度输出和收尾，NaVILA 仍接收 RGB。评分坐标用于评估和原预算查询。估计值稳定后锁定，晚到的语义回复无法覆盖它，外部停令与安全保护仍可以打断执行。 [小试配置](../configs/semantic_isaac_nc037_visible_v1.json) · [红标估计](../visual_parking.py) · [目标管理](../goal_manager.py)

首轮视觉回放混入了地面暖色，修正后先后发现短转和短步刹车后会回弹。第五轮调整后达到原判据。该结果使用实时采集图像和回放动作。单卡实时 NaVILA 权重启动遇到 L40 显存不足，现有 PyTorch 2.3 环境在 Blackwell 上没有可用内核。 [挡板复算](/pub/data/caohy/work/navila_camra_integration/NC-035.YMLX3B/audit.log) · [已知坐标结果](/pub/data/caohy/work/navila_camra_integration/NC-036.LFNGZE/known-pose-2/manual/full/result.json) · [红标复算](/pub/data/caohy/work/navila_camra_integration/NC-037.1m8dKB/audit.log) · [实时推理失败](/pub/data/caohy/work/navila_camra_integration/NC-037.1m8dKB/visible/semantic/full/inference/worker.log) · [现有环境的 Blackwell 探测](/pub/data/caohy/work/navila_camra_integration/NC-037.1m8dKB/blackwell.log)

NC-038 使用物理 GPU 1、2、5 承载同一个 NaVILA 模型的 8、12、12 层语言解码器，GPU 1 还负责视觉编码及文本输入输出。GPU 0 用于 Isaac 渲染。直接跨卡执行在第一次生成时报 CUDA 错误，独立张量复制也出现数据不一致。经主机中转后，用 NC-025 六槽各两段原始图文输入核对，12 个动作均与原结果一致，端到端回复耗时 1.69–2.28 秒。 [直接跨卡日志](/pub/data/caohy/work/navila_camra_integration/NC-038-multigpu.NNTVIs/worker.log) · [复制探测](/pub/data/caohy/work/navila_camra_integration/NC-038-diagnostic.hudyq2/diagnostic.log) · [动作对照](/pub/data/caohy/work/navila_camra_integration/NC-038-host-staged.VU998c/comparison.json) · [六轮登记](/pub/data/caohy/work/navila_camra_integration/NC-038-formal.ORVvwl/registration.json)

## NC-038 正式复跑

| 场景与预算 | NC-026 基线 | NC-038 停车或结束原因 | 位置误差（厘米） | 朝向误差（°） | 机械功（J，基线 → 本次） |
| --- | --- | --- | ---: | ---: | ---: |
| 直走红标，固定 | 超时 | 视觉收尾停稳 | 3.76 | 4.99 | 309.86 → 90.61 |
| 直走红标，搜索 | 超时 | 视觉收尾停稳 | 2.00 | 4.37 | 321.05 → 90.56 |
| 转向找红标，固定 | 超时 | 视觉收尾停稳 | 2.08 | 0.74 | 319.12 → 97.04 |
| 转向找红标，搜索 | 超时 | 视觉收尾停稳 | 4.53 | 0.17 | 307.44 → 105.97 |
| 蓝挡板，固定 | 活动目标失败 | 前进目标反复被拒，超时 | 6.97 | 4.03 | 98.81 → 42.64 |
| 蓝挡板，搜索 | 活动目标失败 | 前进目标反复被拒，超时 | 7.49 | 4.03 | 101.99 → 41.29 |

原模型停令口径为 0/6。纳入视觉收尾后，四轮红标场均在预算内安全成功。两轮蓝挡板场各有 28 条前进指令被安全检查拒绝，机器人等待至 30 仿真秒超时。六轮均无碰撞、跌倒、越界、缓冲区进入或超预算。76 条模型回复均有效，单次推理最长 2.58 秒，从请求到决策最长 4.16 秒。机械功按整轮统计，基线与复跑的结束条件不同。 [批次日志](/pub/data/caohy/work/navila_camra_integration/NC-038-formal.ORVvwl/batch.log) · [逐轮核验](/pub/data/caohy/work/navila_camra_integration/NC-038-sync.FiimWE/evidence-check.log)

独立复算覆盖六轮共 25800 个物理步。由原始位姿、挡板几何、速度读回和关节记录复核安全事件、停车和机械功。四轮红标场从保存的 RGB-D 重算出同一接管目标，收到停令后下一步速度指令归零，再连续 100 个物理步低于停稳阈值。两轮蓝挡板场均未触发保护停令，按安全拒绝后超时记录。 [正式复算](/pub/data/caohy/work/navila_camra_integration/NC-038-audit.O22QaI/recomputed.json) · [NC-026 复算回归](/pub/data/caohy/work/navila_camra_integration/NC-038-audit.O22QaI/baseline-regression.json)

在 tiger12 的 tmux 中，从 `Paper/NaVILA_CaMRA` 使用冻结 Isaac 环境及导航、校准模块路径复算。最后一个输出路径须为新文件。

```bash
bash /pub/data/caohy/work/navila_camra_integration/NC-035.YMLX3B/run.sh \
  -m NaVILA_CaMRA.integration.recompute_formal \
  /pub/data/caohy/work/navila_camra_integration/NC-038-formal.ORVvwl/formal.json \
  /新输出目录/recomputed.json \
  --baseline /pub/data/caohy/work/navila_camra_integration/NC-026.dUvxGI/recomputed.json
```
