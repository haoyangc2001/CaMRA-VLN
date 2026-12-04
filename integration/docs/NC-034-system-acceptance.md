# NaVILA 与 CaMRA 仿真验收与复现

2026-11-29 在 tiger12 的 Isaac 环境核验手工、图文、语音和预算入口。手工连续动作和预算回退用当前代码重跑。两批正式图文及挡板补测从保存的相机、位姿、动作和关节日志复算。语音使用八个已登记槽位和两轮视觉停车补测的原始记录复算，并用原 WAV 重新运行 Whisper。 [实施计划](../../../doc/plan/20261125_navila_camra_system_implementation.json) · [本次原始日志与复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2)

2026-11-30 完成起步可见红标的大批量对照及交接，集成工作按 Isaac 仿真范围收尾。计划中 33 项已验收，NC-016 原离线语义验收暂缓，其英文可见方向成绩为 1/3，验收线为 2/3。真机和论文数据同步列在计划范围之外。 [集成计划与工作记录](../../../doc/plan/20261125_navila_camra_system_implementation.json)

## 逐项验收

| 检查 | 证据与结论 |
| --- | --- |
| 任务与版本 | 本次范围内其余任务均已验收。NC-016 的离线语义表现按用户决定暂缓，真机任务和论文数据同步在当前范围之外。冻结的导航包、Go2 v2 控制器及原固定回合均重新核对。 [导航清单](../../CaMRA/navigation/delivery/navigation_bundle_manifest_v1.json) · [固定回合复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/frozen-audit.log) · [控制包核验](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/go2-check.log) |
| 手工动作 | 前进 25 厘米、右转 30°、前进 50 厘米、停车均完成。第 860 步接到停令，第 861 步归零，第 1106 步停稳。左转取自历史 15°、30°、45° 实跑证据。障碍拒绝与绕行从原始数据复算，拒绝后保持零速。 [手工复跑](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/manual-audit.log) · [左右转证据](/pub/data/caohy/work/navila_camra_integration/NC-007.Onpsq4/physical-audit.log) · [障碍复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/obstacles.log) |
| 图文导航 | 起步可见红标、左转后可见红标、途中遇蓝挡板均有固定预算与搜索预算配对，结果见下表。 [原版六轮复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/formal-baseline.json) · [视觉停车六轮复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/formal-parking.json) · [挡板两轮复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/barrier/audit.json) |
| 语音导航 | 两条长句保留方向、红标和半米距离，并进入真实 NaVILA 请求。两轮中途停令都在下一个物理步归零并停稳。启用 RGB-D 后两条长句分别以 1.61、1.63 厘米终点误差停稳。诊断短句仍会把 `red marker` 听成 `landmark`。样本为合成英文 WAV，停令走专用文件入口。 [语音原始对照](NC-028-speech-simulation-results.md) · [本次复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/speech-audit-clean.json) · [重新转写](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/speech-decode.log) |
| 预算 | 五档查询均未判可行时回到预先登记的 341.710 J。手工复跑和预算回退复跑均实际使用 41.667 J，剩余 300.043 J，扣账跨目标连续。正式图文搜索组使用价值网络的二分结果。 [回退决策](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/budget/budget-search/full/budget_decision.json) · [关节日志复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/budget-audit-v2.log) · [搜索规则](NC-023-budget-search.md) |
| 失败与恢复 | 缺失配置退出 2，写入 `REJECTED.json`，随后用有效配置在新目录完成手工回合。动作无效、输入过期和超时的停车记录可回查。当前集成测试 142 项通过。 [配置拒绝](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/rejected/REJECTED.json) · [停车故障记录](/pub/data/caohy/work/navila_camra_integration/NC-008.jEXixf/physical-audit.log) · [回归测试](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/pytest.log) |

## 图文逐轮结果

第一个正式批次 NC-025 按原登记要求由模型发出停令，成功 0/6，挡板两轮进入缓冲区，搜索组两轮超支。NC-038 红标场引入 RGB-D 停靠，成功 4/6，挡板两轮反复拒绝前进并超时。NC-039 独立启用蓝挡板视觉停靠，两轮均停稳。保留各批次分母，挡板补测单列。三批均无碰撞、跌倒或越界记录。 [正式场景及评分](NC-024-formal-simulation-v1.md) · [停车改进](NC-035-038-parking-validation.md) · [蓝挡板原始登记](/pub/data/caohy/work/navila_camra_integration/NC-039-rebalanced.EEucJn/registration.json)

| 批次 | 场景与预算 | 终止结果 | 初始 / 实耗（J） | 超支（J） | 缓冲区步数 | 最长请求到处理（秒） |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| NC-025 | 可见红标，固定 | 超时 | 340.38 / 309.86 | 0 | 0 | 1.86 |
| NC-025 | 可见红标，搜索 | 超时 | 305.99 / 321.05 | 15.06 | 0 | 1.86 |
| NC-025 | 左转找红标，固定 | 超时 | 340.38 / 319.12 | 0 | 0 | 1.85 |
| NC-025 | 左转找红标，搜索 | 超时 | 287.20 / 307.44 | 20.25 | 0 | 1.88 |
| NC-025 | 蓝挡板，固定 | 活动目标失败 | 340.38 / 98.81 | 0 | 1977 | 2.21 |
| NC-025 | 蓝挡板，搜索 | 活动目标失败 | 299.25 / 101.99 | 0 | 2121 | 2.33 |
| NC-038 | 可见红标，固定 | 停稳 | 340.38 / 90.61 | 0 | 0 | 3.31 |
| NC-038 | 可见红标，搜索 | 停稳 | 305.99 / 90.56 | 0 | 0 | 3.43 |
| NC-038 | 左转找红标，固定 | 停稳 | 340.38 / 97.04 | 0 | 0 | 2.95 |
| NC-038 | 左转找红标，搜索 | 停稳 | 287.20 / 105.97 | 0 | 0 | 3.27 |
| NC-038 | 蓝挡板，固定 | 前进被拒后超时 | 340.38 / 42.64 | 0 | 0 | 4.16 |
| NC-038 | 蓝挡板，搜索 | 前进被拒后超时 | 299.25 / 41.29 | 0 | 0 | 4.12 |
| NC-039 | 蓝挡板，固定 | 停稳 | 340.38 / 66.03 | 0 | 0 | 4.82 |
| NC-039 | 蓝挡板，搜索 | 停稳 | 299.25 / 62.80 | 0 | 0 | 3.23 |

NC-038 固定和搜索组各有 2/3 预算内安全成功。两对都成功的场景里，搜索比固定少 0.048 J 和多 8.934 J。NC-039 两轮也均为预算内安全成功，搜索少 3.231 J。搜索组在这些配对中的起步额度较低，实际机械功有增有减，样本限于登记走廊。 [NC-038 配对复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/formal-parking.json) · [NC-039 固定组原始记录](/pub/data/caohy/work/navila_camra_integration/NC-039-rebalanced.EEucJn/fixed/semantic/full/result.json) · [NC-039 搜索组原始记录](/pub/data/caohy/work/navila_camra_integration/NC-039-rebalanced.EEucJn/search/semantic/full/result.json)

场景成功需在 30 仿真秒内完成停车，到评分点不超过 5 厘米、航向偏差不超过 5°，连续 100 个物理步平移速度 ≤ 0.05 m/s、绝对转速 ≤ 0.10 rad/s，全程无碰撞、跌倒或越界。预算内安全成功还要求未进入缓冲区且未超支。正关节机械功按每步各关节 `max(力矩 × 步后角速度, 0) × 0.005 s` 求和，单位 J，计入等待和停稳，预热单列。结果限 Isaac 仿真，耗能口径为正关节机械功。 [评分及数据来源](NC-024-formal-simulation-v1.md)

## 起步可见红标批量对照

72 个登记场景各跑开、关辅助一次，共 144 回合。两组使用相同的 NaVILA 和第二轮 LoRA，以及冻结 Go2 v2 和 CaMRA。开启组额外使用动作方向检查、停稳后换新帧重试和 RGB-D 停车接管，主动搜索关闭。这批使用单独登记的 45 仿真秒上限和 340.38 J 参考预算。 [登记、判分与复算](NC-016-offline-results.md#起步可见地标批量仿真)

开启辅助 68/72（94.4%）安全到达并停稳，关闭辅助 0/72。两组共 144 回合无碰撞、跌倒、越界或进入安全缓冲区。开启组成功回合全部使用 RGB-D 停车接管且在预算内。四次失败包括三次未满足接管条件和一次停车收尾触发停滞判定。证据覆盖登记的两张地图与红标指令，含障碍地图按原场景统计。 [逐回合复算](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/formal-audit.json)

## 版本与运行环境

| 组件 | 本次绑定 |
| --- | --- |
| 仿真与控制 | Isaac Sim 5.1.0.0、Isaac Lab 0.47.2、Python 3.11.18、PyTorch 2.7.0。Go2 v2 包 `camra_go2_velocity_it2999_v2`。导航 10 Hz、控制 50 Hz、物理 200 Hz。 [资源和散列](NC-002-runtime-inventory.md) |
| CaMRA | `nav064_terminal_tail_v1_full_s0`。控制器、地图、资产、余额、足迹和 α/δ 绑定由冻结导航清单加载。 [冻结清单](../../CaMRA/navigation/delivery/navigation_bundle_manifest_v1.json) |
| NaVILA | `a8cheng/navila-llama3-8b-8f` 修订 `b2294e96581454468d6b94f38201f4f965ef48b7`，上游源码 `76b98f233dd0fff05dfcd69435eec6740febff9d`。独立 Python 3.10.22 和 PyTorch 2.3.0。RGB 历史 8 帧，Llama 3 模板，贪心生成最多 32 token。 [推理环境](NC-015-navila-inference.md) |
| 语音 | 本地 `openai/whisper-tiny.en` 修订 `87c7102498dcde7456f24cfd30239ca606ed9063`，Isaac 环境 Transformers 5.22.1，CPU 解码。输入为单声道 16 kHz、16 位 PCM WAV。 [语音接口](NC-027-speech-input.md) |

本次工作区基线为 `1f462d5`，含 NC-028 已验收的语音入口修改。新的手工与预算仿真在 tmux `%115`，正式两批和冻结包检查在 `%116`，挡板、语音和旧手工障碍证据复算在 `%117`。工作目录为 `Paper/NaVILA_CaMRA`，解释器见下。 [环境记录](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/environment.log) · [实跑脚本](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/run-live.sh)

## 运行命令

在 tiger12 的 tmux 中设置环境。每次运行使用新建的父目录，传给程序的回合目录由程序创建。

```bash
cd /pub/data/caohy/repositories/Paper/NaVILA_CaMRA
work=/pub/data/caohy/work/navila_camra_integration
runtime=/pub/data/caohy/run/camra-tiger12-navigation
isaac="$runtime/venv/bin/python"
model="$work/NC-015.Y1ozK6"
weights="$model/snapshot/b2294e96581454468d6b94f38201f4f965ef48b7"
export PYTHONPATH="$PWD/..:$PWD/CaMRA/navigation/src:$PWD/CaMRA/navigation/scripts:$PWD/CaMRA/calibration/src"
export UNITREE_MODEL_DIR=/pub/data/caohy/unitree_model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="$runtime/os-libraries/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out=$(mktemp -d "$work/NC-034-reproduction.XXXXXX")

CUDA_VISIBLE_DEVICES= "$isaac" -B -u -m NaVILA_CaMRA.integration.manual_isaac \
  integration/configs/manual_isaac_nc012_v1.json "$out/manual" --device cpu \
  >"$out/manual.log" 2>&1

CUDA_VISIBLE_DEVICES= "$isaac" -B -u -m NaVILA_CaMRA.integration.budget_validation \
  --search "$out/budget" >"$out/budget.log" 2>&1
```

图文和语音需要 GPU 渲染与推理。以下为 NC-038 已验证的渲染和三张 L40 推理绑定。启动前用 `nvidia-smi` 核对这些卡的可用显存，控制仍跑在 CPU。已有蓝挡板和语音试验也验证过按显存分配的四卡配置，原卡号和层映射在相应登记中。 [三卡登记](/pub/data/caohy/work/navila_camra_integration/NC-038-formal.ORVvwl/registration.json) · [挡板四卡登记](/pub/data/caohy/work/navila_camra_integration/NC-039-rebalanced.EEucJn/registration.json) · [语音四卡登记](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/batch-registration.json)

```bash
render=GPU-1d7d27bd-886f-125b-83d8-607339dcb9d4
model_gpus=GPU-86c14d5e-f75a-182e-db8e-72bc75acaba8,GPU-0b165b08-9911-316d-dcad-c0736772242a,GPU-f79c5fa5-9291-c919-9903-8fabff9e949d
common=(--device cpu --model-python "$model/venv/bin/python" --weights "$weights"
        --model-gpu "$model_gpus" --reply-timeout-s 8)
scene=integration/configs/semantic_isaac_nc037_visible_v1.json

CUDA_VISIBLE_DEVICES="$render" timeout --kill-after=15s 1800s "$isaac" -B -u \
  -m NaVILA_CaMRA.integration.semantic_isaac "$scene" "$out/text" \
  "${common[@]}" --budget-policy fixed >"$out/text.log" 2>&1

CUDA_VISIBLE_DEVICES="$render" timeout --kill-after=15s 1800s "$isaac" -B -u \
  -m NaVILA_CaMRA.integration.semantic_isaac "$scene" "$out/voice" \
  "${common[@]}" --budget-policy fixed --speech-weights "$work/NC-027.qpLjHL/weights" \
  --voice-instruction "$work/NC-028.VOOSdH/audio/normal.wav" >"$out/voice.log" 2>&1
```

用 `--budget-policy search` 和一条新输出路径复现搜索组。转向场使用 NC-038 登记的 `scenes/semantic_isaac_nc024_turn_v1.json`。蓝挡板视觉停车用仓库的 `integration/configs/semantic_isaac_nc039_blocked_v1.json`。正式槽位、光学参数和历史运行顺序见原登记。运行中停车的 WAV 通过 `--voice-stop` 指定的新路径原子发布。 [转向场配置](/pub/data/caohy/work/navila_camra_integration/NC-038-formal.ORVvwl/scenes/semantic_isaac_nc024_turn_v1.json) · [挡板场配置](../configs/semantic_isaac_nc039_blocked_v1.json) · [停令复现](NC-028-speech-simulation-v1.md)

## 日志与复算

新场景从 `integration/configs` 相应样例出发，地图 ID 与哈希对应冻结地图。语义入口载入场景并设置相机，`frames.json`、`rgb/` 和 `inference/ready.json` 分别给出帧、图像和推理绑定。首个请求及后续动作可从 `inference/*-request.json`、`*-reply.json`、`goals.json` 和 `feedback.json` 对齐。语音另有 `speech.json`。手工结果在 `manual/full`，图文与语音在 `semantic/full`，预算回退在 `budget-search/full`。各自的 `result.json`、`substeps.json`、`commands.json` 和 `energy.npz` 用于读结果、核对速度和复算机械功。 [语义入口](../semantic_isaac.py) · [相机](../rgb_camera.py) · [目标管理](../goal_manager.py)

失败后先查回合顶层的 `REQUEST.json`、`REJECTED.json`、`ERROR.json`、`FINISHED.json` 和终止原因。Isaac 清理可能返回 0，业务结果以 `result.json` 为准。遇到启动或存储异常保留原目录和日志，修正路径或设备后从新目录运行。原版两轮语音长句超时和旧挡板回合失败可从以下复算入口回查。

```bash
"$isaac" -B -m NaVILA_CaMRA.integration.recompute_formal \
  integration/configs/formal_sim_nc024_v1.json "$out/formal-baseline.json"
"$isaac" -B -m NaVILA_CaMRA.integration.recompute_formal \
  "$work/NC-038-formal.ORVvwl/formal.json" "$out/formal-parking.json" \
  --baseline "$out/formal-baseline.json"
"$isaac" -B "$work/NC-028-retest.eKw81V/audit_retest.py" >"$out/speech-audit.json"

mkdir "$out/barrier-audit"
for item in fixed search shared-inference exit-codes.json; do
  ln -s "$work/NC-039-rebalanced.EEucJn/$item" "$out/barrier-audit/$item"
done
"$isaac" -B "$work/NC-039-rebalanced.EEucJn/live-audit.py" \
  "$out/barrier-audit" "$work/NC-038-formal.ORVvwl"
"$isaac" -B -m pytest -q integration/tests
```

复算 JSON 中的 `source` 和 `slots[].output` 组合为原始回合目录。蓝挡板的 `fixed`、`search` 对应各自的 `semantic/full`，语音配对和补测路径见 NC-028 报告。预算复算首次尝试在手工结果中读取语义入口专用字段，改从 `feedback.json` 读取停令后通过。原运行数据无需变更。 [首次复算](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/budget-audit.log) · [核对脚本与结果](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/audit-budget.py) · [通过记录](/pub/data/caohy/work/navila_camra_integration/NC-034.HbPmg2/budget-audit-v2.log)
