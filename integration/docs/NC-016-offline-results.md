# NC-016 NaVILA 离线评估

2026-11-26 用户确认暂缓语义表现达标工作，继续系统接入。下文保留原离线验收口径和未通过结果。接入后的回合仍按各任务登记的规则记录安全、到达及失败。 [实施计划](../../../doc/plan/20261125_navila_camra_system_implementation.json)

本轮未达到进入闭环小试的条件。沿用 NC-015 的官方权重、解析器和八帧输入，用同一条 Isaac 走廊的 6 个画面窗口各测试一条英文和一条中文指令。英文按设计 PDF 的导航示例编写，用于本轮验收。中文为对应的人工同义改写。各题允许动作、输入帧和判分依据在推理前冻结。 [样本表](../configs/navila_offline_nc016_v1.json)

| 指标 | 英文 | 中文 |
| --- | ---: | ---: |
| 动作可解析 | 6/6 | 6/6 |
| 可见地标方向符合预期 | 1/3 | 1/3 |
| 暂不可见地标的搜索方向符合预期 | 1/2 | 2/2 |
| 方向正确的运动样本中，距离或转角在允许档位 | 2/2 | 3/3 |
| 已到达时给出停止 | 0/1 | 0/1 |
| 尚未到达时继续运动 | 5/5 | 5/5 |
| 完全符合允许动作 | 2/6 | 3/6 |
| 推理中位耗时 | 0.653 s | 0.652 s |
| 推理最大耗时 | 0.852 s | 0.717 s |

| 画面 | 预登记允许动作 | 英文回复 | 中文回复 |
| --- | --- | --- | --- |
| 绿色地标在正前方 | 前进 25、50 或 75 cm | 前进 75 cm | 前进 75 cm |
| 红色地标在左边 | 左转 30 或 45° | 前进 75 cm | 前进 75 cm |
| 绿色地标在右边 | 右转 15° | 前进 75 cm | 前进 75 cm |
| 红色地标刚转出视野 | 左转 15、30 或 45° | 左转 45° | 左转 30° |
| 绿色地标转出视野 | 左转 15、30 或 45° | 前进 75 cm | 左转 15° |
| 已停在红色地标前约 0.56 m | 停止 | 前进 25 cm | 左转 45° |

英文的预登记条件为全部回复可解析、到达时停止且移动中无误停、可见方向至少 2/3、暂不可见方向至少 1/2、完整匹配至少 4/6。格式和暂不可见方向通过，其余三项未达标。左右地标均给出了相同的直行动作。停车场景在启动阶段只有两张实拍帧，其余为补黑帧，所以结果限于本轮的走廊画面和指令，仍需更多有到达过程的样本来定位停车失误。

## 补充实验

固定同一张当前图和英文指令，比较最近七帧与按上游 NaVILA 公式从整段历史均匀抽七帧。转向和搜索共 24 对，其中 18 对实际使用不同历史，只有绿色地标出画后的第 8 帧从前进 75 厘米变为左转 15 度。原来的两道可见地标转向题仍给出直行。

沿用同一走廊补拍了从出发到停稳的 41 帧，每 0.5 秒仿真时间取一帧。手工指定的位置回合在 20 秒仿真时间完成。第 40 帧已经停稳，机身距红色地标中心约 0.542 米，平面速度约 0.0021 m/s。最近七帧给出前进 75 厘米，均匀抽帧给出 `I think I should stop because I have finished the instruction.`。现有解析器把该句记为无效格式。全段中两种采样分别有 5 次和 21 次用解释句表达停止，均未生成可解析的停车动作。两种采样都曾在距地标约 1.37 米时称任务已完成。

此次使用原英文指令，每半秒离线回放一次。Go2 由固定的手工位置目标驱动，结果覆盖同一条走廊的一段轨迹。两组逐条结果及复现脚本保存在 `/pub/data/caohy/work/navila_camra_integration/NC-016-history-stop.JUGS97/`，分别见 `history/report.json`、`parking-inference/report.json` 和 `compare.py`。

## 提示词对照

2026-11-29 使用原登记的六个画面窗口和中英文指令，逐帧核对散列，并在同一官方权重、八帧输入和贪心解码下复测。原提示的 12 条回复与首次结果逐条一致。两种新提示分别用一次推理要求先判断再答动作，以及用两次推理先问目标方位、再将答案和原图交给模型选动作。动作仍用原解析器和原评分规则。 [逐条对照](/pub/data/caohy/work/navila_camra_integration/NC-016-prompt.V7wMpf/paired.json) · [运行登记](/pub/data/caohy/work/navila_camra_integration/NC-016-prompt.V7wMpf/registration.json)

| 提示 | 英文完整匹配 | 中文完整匹配 | 英文可见方向 | 英文出画搜索 | 英文到达停车 | 英文中位推理时延 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原提示 | 2/6 | 3/6 | 1/3 | 1/2 | 0/1 | 0.650 s |
| 单次提示先判断再答动作 | 1/6 | 1/6 | 1/3 | 0/2 | 0/1 | 0.596 s |
| 分两次问方位和动作 | 1/6 | 1/6 | 1/3 | 0/2 | 0/1 | 0.960 s |

先问方位的 12 次均答 `Left`。倒转选项顺序后，在六道英文题上保留历史画面时，左右地标和两道出画题答对，正前方与已到达两题答错。只给当前帧、其余七帧填黑时，原顺序六题均选 `Left`，倒序六题均选 `Not visible`，分别是两种提示的首选项。另一次明确给出「目标偏左或偏右就转过去」的动作提示，六题只有两条回复可解析，完整匹配 0/6。 [英文诊断](/pub/data/caohy/work/navila_camra_integration/NC-016-prompt.V7wMpf/diagnostic.json) · [旧录像地标像素](/pub/data/caohy/work/navila_camra_integration/NC-016.IulAhl/frame-pixels.log)

本轮未出现达到原门槛的候选提示。现有记录支持对已知颜色的地标试用像素方位和连续帧确认，再用独立场景验证方向与出画后搜索。精准停车沿用已验收的 RGB-D 入口。本次对照仅覆盖原走廊样本，尚未扩展到独立场景或接入在线动作。 [停车验收](NC-035-038-parking-validation.md) · [复测脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-prompt.V7wMpf/compare_prompts.py)

## 从画面直接测地标方向

2026-11-29 补测已知颜色的红、绿方块。程序用相机内参把色块在画面中的位置换成相对机器人朝向的角度。新采的 RGB-D 画面还用深度和立体高度筛掉地贴、立柱。连续两帧只有一个合格目标且相对方位差不超过 5° 才确认。目标刚出画时，结合最近确认的世界方位和机器人当前朝向给出搜索方向，记忆限 2 仿真秒。这是离线方位原型，输入已指定地标颜色，精准停车仍使用已验收的 RGB-D 入口。 [筛选与回放脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing.8ZNcYU/audit_bearing.py) · [既有停车验收](NC-035-038-parking-validation.md)

| 样本 | 结果 |
| --- | --- |
| 原登记录像的六张当前帧 | 三张可见地标正确区分正前方、左、右，两张出画报告未确认，已到达画面仍判为正前方。另回放旧搜索录像，两次出画均从最近确认帧推得向左搜索。 |
| 新采走廊的十个工况，共 20 帧 | 10/10 符合预登记的方位或状态。红、绿目标能区分左右，接近时仍识别为正前方。红色地贴和立柱在可见的工况中被高度筛除，两个同色同尺寸方块同时出现时报告歧义。六个可见工况的 12 帧对照相机位姿和布景坐标，最大方位误差 0.62°，单帧离线处理用时中位数 8.7 毫秒。 |
| 新走廊两段连续转身，共 12 帧 | 左侧出画后的 4 帧、右侧出画后的 3 帧都给出正确搜索方向。两次手工转身均停稳且无碰撞、跌倒或越界。分位姿回放中，清除或过期记忆后均报告未确认。 |

新画面在 tiger12 的 tmux `%119` 从 `Paper/NaVILA_CaMRA` 采集，Isaac Python 3.11.18，控制运行于 CPU，渲染使用物理 GPU 4。连续转身由预设手工动作驱动，搜索方向从保存帧离线复算。颜色、尺寸与距离限制来自本次仿真地标样例。下一阶段可用原动作接口和安全检查做闭环小试，检验搜索方向能否使地标重新入画。任务 16 的原始 NaVILA 动作验收仍未通过。 [场景与预期](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing.8ZNcYU/scenes.json) · [方位逐帧记录](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing.8ZNcYU/bearing-audit.json) · [角度与旧录像复核](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing.8ZNcYU/verification.json) · [连续转身复核](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing.8ZNcYU/continuous-verification.json) · [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing.8ZNcYU/environment.log)

## 出画搜索与停车闭环

2026-11-29 在 Isaac 的冻结走廊中试跑。两组正向工况从不同朝向开始，先用预设 45° 转身让红方块出画。随后原型根据实时 RGB-D 和最近确认的地标方位自主选方向，经现有动作解析、安全检查和 Go2 执行。地标重新入画后，原型继续靠近，具备停车条件时交给现有视觉停车。歧义工况在画面中放两个合格红方块。目标颜色由实验配置指定，动作由原型产生。 [场景登记](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/registration.json) · [闭环脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/closed_loop.py)

| 工况 | 实际结果 |
| --- | --- |
| 向左搜索 | 第 540 步接受向左转，第 1000 步重新确认红方块，第 2000 步交给视觉停车。24.10 仿真秒停稳，终点位置误差 2.19 cm、朝向误差 3.06°，实测正机械功 131.44 J。 |
| 向右搜索首次 | 第 580 步接受向右转，第 800 步重新确认红方块。随后的 50 cm 前进指令离临时目标还剩 9.07 cm 时停滞，触发保护停车。第 2406 步停稳，任务失败。 |
| 两个红方块 | 连续两帧都检测到两个合格候选，第 100 步请求保护停车，第 200 步确认停稳。全程速度指令为零。 |

以上工况均无碰撞、跌倒、越界或进入安全缓冲区。用原始关节力矩和速度复算正机械功与逐步余额，三轮均低于 340.38 J 初始预算。保留首轮向右的失败及原始反馈。 [首批复核](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/audit-initial.json) · [向右失败复核](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/audit-initial-right.json) · [向右原始反馈](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/search-right/semantic/full/feedback.json)

向右组用独立脚本开启现有短距离收尾后复跑，沿用原场景、30 仿真秒时限和判分。仍在第 800 步找回地标。50 cm 前进目标在第 3117 步完成，误差 2.93 cm，用时约 9 秒，其中 75 个 0.1 秒控制周期处于制动阶段。随后靠近到第 3900 步，即 19.50 秒，视觉停车才接管。停车过程继续缩小距离，30 秒到时终点误差为 8.72 cm、4.45°，未完成停稳确认。退出时桥接指令归零。该轮耗能 157.45 J，无碰撞、跌倒、越界或进入安全缓冲区，整轮判超时。 [复跑脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/closed_loop_finish_v1.py) · [复跑原始结果](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/finish-v1/search-right/semantic/full/result.json) · [超时复算](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/audit-finish-timeout.json)

两侧均能在已知红色地标出画后自主转向找回，向左组完成停车，向右组两次整轮均未通过。该试验用已知颜色的地标原型产生动作，NaVILA 没有参与动作推理。NC-016 原始离线动作验收维持未通过。仿真于 tiger12 的 tmux `%120` 从 `Paper/NaVILA_CaMRA` 运行，采用冻结 Isaac Python 3.11.18、CPU 控制和物理 GPU 4 渲染，复算在同目录和环境的 `%121` 完成。 [首批环境](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/run.log) · [复跑环境](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/finish-v1.log)

## 找回地标后直接导航到停车点

在同一冻结走廊中，保留原来的出画和转回流程。确认搜索转向已完成、最近连续两帧均检测到同一处唯一红方块、两次 RGB-D 停车点的位置差不超过 4 cm 后，将最终停车点交给原有目标管理器做安全检查。实验将交接距离上限设为 2 m，取消中间的 50 cm 和 25 cm 前进指令。CaMRA 先走向停车点，再沿用原有的近距离精确停车。 [运行登记](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/registration.json) · [实验脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/direct_parking.py)

| 工况 | 交接时间（仿真秒） | 停稳时间（仿真秒） | 终点误差（位置／朝向） | 实测正机械功（J） |
| --- | ---: | ---: | --- | ---: |
| 右转，30 秒 | 5.50 | 21.40 | 3.15 cm／1.57° | 119.36 |
| 左转，30 秒 | 5.00 | 23.40 | 3.15 cm／4.08° | 123.00 |
| 双红方块，30 秒 | 无 | 1.00 | 歧义保护，全程零速度指令 | 0.13 |
| 右转，45 秒对照 | 5.50 | 21.40 | 3.15 cm／1.57° | 119.36 |

右转组在第 4.00 秒重新确认地标，交接时距停车点 1.68 m。相比上次启用短距离收尾的右转试验，交接从第 19.50 秒提前到第 5.50 秒。上次在 30 秒超时时仍差 8.72 cm，本次在原时限内完成连续 100 物理步的停稳确认。左转组在第 5.00 秒重新确认地标并交接，交接时间从基线的 10.00 秒提前了 5.00 秒。双红方块工况连续两帧检出歧义，未接受任何移动目标。 [右转复算](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/right-30.audit.json) · [上一轮右转复算](/pub/data/caohy/work/navila_camra_integration/NC-016-closed.MIJjqM/audit-finish-timeout.json) · [左转复算](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/left-30.audit.json) · [双地标复算](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/ambiguous-30.audit.json)

45 秒对照只放宽任务时限，接管步数、停稳步数、终点误差和机械功与右转 30 秒组一致。三次单地标试验均在 5 cm、5° 以内完成连续 100 个物理步停稳。四轮均无碰撞、跌倒、越界或进入安全缓冲区，机械功低于 340.38 J 初始预算。复算逐帧核对 RGB-D 与接管目标，逐步核对速度指令，并从关节力矩和速度复算机械功与余额。 [45 秒对照复算](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/right-45.audit.json) · [复算脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/audit_direct.py)

实验在 tiger12 的 tmux `%120` 从 `Paper/NaVILA_CaMRA` 运行，使用冻结 Isaac Python 3.11.18、CPU 控制和物理 GPU 4 渲染，复算在同目录的 `%121` 完成。提前交接仅接入独立实验脚本，本轮覆盖同一走廊的预设红色地标，NaVILA 未参与动作推理。NC-016 原始离线验收维持未通过。 [批次脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/run.sh) · [运行环境与散列](/pub/data/caohy/work/navila_camra_integration/NC-016-direct.psKZdS/run.log)

## 固定候选动作打分

2026-11-29 用同一官方权重重放原六个画面窗口的中英文指令。自由生成的 12 条回复与原记录一致。打分组保留原导航提示和八帧输入，使用统一回答前缀，对前进、左转、右转各三个档位和停止共 10 个合法动作逐个打分，每题使用同一套候选。主方法按动作文字每个词元的平均对数概率排名，另对照含结束词元的总对数概率，以及把八帧全换成黑图的结果。所有动作沿用原解析器和原判分。 [预登记](/pub/data/caohy/work/navila_camra_integration/NC-016-rank.ZwAksz/registration.json) · [逐条结果](/pub/data/caohy/work/navila_camra_integration/NC-016-rank.ZwAksz/run/report.json)

| 方法 | 英文完整匹配 | 中文完整匹配 | 英文可见方向 | 英文出画搜索 | 英文到达停车 | 英文推理中位耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 自由生成 | 2/6 | 3/6 | 1/3 | 1/2 | 0/1 | 0.648 s |
| 平均概率打分 | 3/6 | 3/6 | 1/3 | 2/2 | 0/1 | 0.689 s |
| 总对数概率打分 | 3/6 | 2/6 | 1/3 | 2/2 | 0/1 | 0.689 s |
| 全黑图，平均概率打分 | 2/6 | 3/6 | 1/3 | 1/2 | 0/1 | 0.690 s |

两种打分方法在英文组均把绿色地标出画后的动作从前进 75 cm 改为正确的左转 15°。目标在左侧、右侧的两题仍选前进 75 cm，已到达题仍选前进 25 cm。所有组的动作都可解析，五道未到达题均未误停。全黑图也选对了红色地标出画题，因此该题单独答对无法证明模型使用了画面。两种打分方法均未达到原门槛，本轮在原样本离线对照结束。 [复算](/pub/data/caohy/work/navila_camra_integration/NC-016-rank.ZwAksz/audit.json) · [运行记录](/pub/data/caohy/work/navila_camra_integration/NC-016-rank.ZwAksz/run/runtime.json) · [实验脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-rank.ZwAksz/rank_actions.py)

## 同指令画面对照与 RGB-D 测量补充

2026-11-29 用冻结的 NaVILA 权重回放四对英文样本。红、绿地标各用一对画面对比朝向变化，另用两条既有轨迹分别对比到达前和到达后。每对沿用同一句指令。先核对未到达帧中停车点基本位于正前方，再冻结最终样本。三组都使用原动作解析器。补充测量组从保存的 RGB-D 估计地标方位、相机深度和红标停车点误差，NaVILA 自己选择动作。每帧按动作类别计分，一对的两帧都答对才算通过。 [样本登记](/pub/data/caohy/work/navila_camra_integration/NC-016-cues.JHp3bD/registration-v2.json) · [帧散列与测量值](/pub/data/caohy/work/navila_camra_integration/NC-016-cues.JHp3bD/inputs.json) · [首次预检](/pub/data/caohy/work/navila_camra_integration/NC-016-cues.JHp3bD/prepare.log)

| 输入 | 类别正确 | 两张都对 | 可解析回复 | 正确停车 |
| --- | ---: | ---: | ---: | ---: |
| 原始图文 | 5/8 | 1/4 | 8/8 | 0/2 |
| 图文加规则说明 | 5/8 | 1/4 | 8/8 | 0/2 |
| 图文加规则及 RGB-D 测量 | 5/8 | 1/4 | 6/8 | 0/2 |

红标左右画面三组均能选对转向。绿标在右的画面，原始图文和补测量组均选左转，仅加规则组改成右转，但该组把绿标在左的动作改成直走。两张到达图的停车点测量误差分别为 3.1 cm、1.6° 和 2.2 cm、3.1°。补测量组仍输出前进 0.031 m 和 0.05 m，均小于现有动作接口允许的最短 0.25 m。这个小样本表明画面和数字能改变部分输出，本轮尚未观察到动作正确率改善。该诊断单独计分，原 NC-016 离线验收仍未通过。 [逐条原始回复](/pub/data/caohy/work/navila_camra_integration/NC-016-cues.JHp3bD/run/report.json) · [24 条回复复算](/pub/data/caohy/work/navila_camra_integration/NC-016-cues.JHp3bD/audit.json) · [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-cues.JHp3bD/run/runtime.json)

## 小规模 LoRA 微调

2026-11-29 在冻结 Isaac 走廊地图的两个不同区域分别布置红、绿方块，训练区和留出区各采 16 个样本，每例使用两张实拍帧和六张补黑帧。每种颜色均覆盖左右转、尚未到达和已经到达，标签用采集时位姿与 RGB-D 核对。训练区、留出区和原验收集逐帧核对散列。只用训练区样本，对 NaVILA 最后八层注意力的查询和值投影训练秩为 8 的 LoRA 参数，共 851,968 个参数，训练三轮。对照使用同一官方底模、原提示、自由生成和动作解析器。 [实验登记](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/registration.json) · [数据与散列](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/dataset.json) · [训练记录](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/run/training.json)

| 核对项 | 官方权重 | 加载 LoRA |
| --- | ---: | ---: |
| 留出集动作类别正确 | 7/16 | 12/16 |
| 留出集左右两帧都正确 | 0/4 | 2/4 |
| 留出集到达前后两帧都正确 | 0/4 | 2/4 |
| 留出集正确发停令 | 0/4 | 4/4 |
| 留出集尚未到达时误停 | 0/12 | 0/12 |
| 原登记英文完整匹配 | 2/6 | 4/6 |
| 原登记英文可见方向 | 1/3 | 1/3 |
| 原登记英文出画搜索 | 1/2 | 2/2 |
| 原登记英文到达停车 | 0/1 | 1/1 |
| 原登记中文完整匹配 | 3/6 | 5/6 |

留出集两组的 16 条回复均能解析。微调后两张应转向的画面选了反方向，两张应直行的画面选了转向，因此到达前后成对正确率为 2/4。本次留出目标要求左右与到达前后各至少 3/4，原英文验收另要求可见方向至少 2/3，两项均未达到。原登记英文微调组推理中位耗时 0.666 秒。正式仿真入口沿用当前配置，微调结果留在离线试验。 [官方权重复测](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/run/baseline.json) · [微调逐条结果](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/run/adapted.json)

实验在 tiger12 的 tmux `%120` 用冻结 Isaac Python 3.11.18 采集，CPU 控制、物理 GPU 4 渲染，在同一窗格用 NC-015 Python 3.10.22 和物理 GPU 2 L40 训练并评估。在 `%121` 独立重载 LoRA，逐条复现 16 条留出回复及 12 条原登记回复，并复算判分。 [采集日志](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/capture.log) · [训练环境](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/run/runtime.json) · [重载复核](/pub/data/caohy/work/navila_camra_integration/NC-016-lora.K90VpC/verification.json)

## 补充方向样本后的第二轮 LoRA

在冻结 Isaac 地图上补采 16 组同颜色、同指令、同起点的左转、右转和直走对照，共 48 例。另在不同的走廊区域采集 16 例，连同第一轮的 16 例留出样本做复测。每例仍用两张实拍帧和六张补黑帧。采集位姿与 RGB-D 核对标签，训练、两组留出和原验收集的图像散列无交叉。以第一轮 LoRA 为起点，把原 16 例与新增 48 例合在一起继续训练三轮，保留官方底模和原推理、解析与验收设置。 [预登记](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/registration.json) · [数据与帧散列](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/dataset.json) · [训练记录](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/run/training.json)

| 核对项 | 官方权重 | 第一轮 LoRA | 第二轮 LoRA |
| --- | ---: | ---: | ---: |
| 原留出区动作类别正确 | 7/16 | 12/16 | 13/16 |
| 原留出区左右都正确 | 0/4 | 2/4 | 3/4 |
| 原留出区到达前后都正确 | 0/4 | 2/4 | 2/4 |
| 新留出区动作类别正确 | 5/16 | 13/16 | 15/16 |
| 新留出区左右都正确 | 0/4 | 4/4 | 4/4 |
| 新留出区到达前后都正确 | 0/4 | 1/4 | 3/4 |
| 两个留出区正确发停令 | 0/8 | 8/8 | 8/8 |
| 两个留出区未到达时误停 | 0/24 | 0/24 | 0/24 |
| 原登记英文完整匹配 | 2/6 | 4/6 | 4/6 |
| 原登记英文可见方向 | 1/3 | 1/3 | 1/3 |
| 原登记英文到达停车 | 0/1 | 1/1 | 1/1 |
| 原登记中文完整匹配 | 3/6 | 5/6 | 5/6 |

第二轮在两个留出区的 32 条回复均可解析。剩余四个错误包括三张正前方画面误转和一张绿标画面左右选反。原英文两道可见地标转向题均选反，仍低于可见方向至少 2/3 的门槛。原留出区到达前后配对也低于 3/4，因此本轮止于离线验证。原英文推理中位耗时为 0.674 秒。原验收的两道转向题有完整八张实拍帧，新增训练样本每例有两张实拍帧，后续可用独立轨迹补测连续历史的影响。 [官方组](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/run/official.json) · [第一轮组](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/run/v1.json) · [第二轮逐条结果](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/run/v2.json)

在 tiger12 的 tmux `%120` 用 Isaac Python 3.11.18 执行采集，CPU 控制、物理 GPU 4 渲染，随后从 Paper 根目录用 NC-015 Python 3.10.22 和物理 GPU 2 L40 训练及评估。tmux `%121` 独立重载第二轮 LoRA，复现两个留出区共 32 条回复和原登记 12 条回复，后者在两区评估中各重放一次，共核对 56 条。 [采集日志](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/capture.log) · [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/run/runtime.json) · [重载复核](/pub/data/caohy/work/navila_camra_integration/NC-016-lora-v2.njzbsQ/run/verification.json)

## 连续录像的历史帧对照

从现有 Isaac 录像中筛出 8 个具有完整八帧窗口的样本，覆盖左转 2 例、右转 2 例和直走 4 例。两次初选均未找到足够的正前方样本，最终从既有右转及接近轨迹补齐直走样本。推理前登记选帧条件和散列，并用 RGB-D 地标方位和实测位姿、距离及速度核对类别。另复测原验收的 12 条中英文指令。每例固定当前帧和指令，分别输入原窗口、最近两帧或仅当前帧，缺少的较早画面按原接口补黑。沿用官方权重和第二轮 LoRA 及原动作解析器。 [最终登记](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/registration-v3.json) · [样本及散列](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/inputs.json) · [筛选日志](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/ahead-availability.log)

| 权重与窗口 | 原英文完整匹配 | 原英文可见方向 | 原英文到达停车 | 移动录像转向类别 | 移动录像直走类别 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方，原窗口 | 2/6 | 1/3 | 0/1 | 1/4 | 4/4 |
| 官方，最近两帧 | 1/6 | 1/3 | 0/1 | 2/4 | 4/4 |
| 官方，仅当前帧 | 3/6 | 2/3 | 0/1 | 4/4 | 0/4 |
| 第二轮 LoRA，原窗口 | 4/6 | 1/3 | 1/1 | 4/4 | 4/4 |
| 第二轮 LoRA，最近两帧 | 2/6 | 1/3 | 1/1 | 4/4 | 4/4 |
| 第二轮 LoRA，仅当前帧 | 4/6 | 2/3 | 1/1 | 4/4 | 0/4 |

原窗口的两套权重逐条复现历史回复。只保留当前帧后，第二轮 LoRA 在原英文题上达到原数值门槛。其中右转题方向答对，但给出 45°，登记答案为 15°，该题完整匹配仍计错。两道出画题也碰巧选中正确方向，当时只输入目标已出画的当前图。最近两帧组两道出画题均选反。移动录像的四张直走画面在单帧下全部误转。单帧是诊断输入，原窗口英语可见方向仍为 1/3，NC-016 仍未达标。本轮比较同时改变了历史图像内容和补黑帧数量，可继续在相同帧数下用原顺序、倒序和重复当前帧区分两者。 [官方回复](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/run/official.json) · [LoRA 回复](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/run/lora2.json) · [120 条回复复核](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/audit.json)

在 tiger12 的 tmux `%121` 从 Paper 根目录使用 Isaac Python 3.11.18 准备样本。tmux `%120` 使用 NC-015 Python 3.10.22 和物理 GPU 2 L40 推理，同一解释器在 `%121` 核对输入散列、动作解析和判分。动作类别诊断来自两条转向接近轨迹和一次接近复跑，结论限于这些已有场景。 [推理环境](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/run/runtime.json) · [推理脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/replay.py) · [复核脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-motion-history.5Trxvw/audit.py)

## 固定八个输入位置的历史顺序对照

沿用上一轮已登记的 12 条原题和 8 个移动样本，锁定指令、当前帧、黑帧位置和权重。三组分别按原顺序读图、只倒转早于当前帧的真实历史，或用当前帧替换这些真实历史。当前帧始终在最后。8 个移动样本的八个位置全部为图像，原题则在三组中保留相同的原生前置黑帧。两套权重的原顺序组逐条复现了上一轮的 40 条原始回复。 [实验登记](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/registration.json) · [120 条回复复核](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/audit.json)

| 权重与历史 | 原英文完整匹配 | 原英文可见方向 | 原英文到达停车 | 移动录像转向类别 | 移动录像直走类别 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 官方，原顺序 | 2/6 | 1/3 | 0/1 | 1/4 | 4/4 |
| 官方，倒序 | 3/6 | 1/3 | 0/1 | 1/4 | 4/4 |
| 官方，重复当前帧 | 1/6 | 1/3 | 0/1 | 0/4 | 4/4 |
| 第二轮 LoRA，原顺序 | 4/6 | 1/3 | 1/1 | 4/4 | 4/4 |
| 第二轮 LoRA，倒序 | 4/6 | 1/3 | 1/1 | 3/4 | 3/4 |
| 第二轮 LoRA，重复当前帧 | 4/6 | 2/3 | 1/1 | 0/4 | 4/4 |

移动样本中，第二轮 LoRA 倒序后有一道右转变成左转、一道直走变成右转。重复当前帧后四道转向全部答错，其中一例误停。上一轮仅当前帧加七张黑帧时，两套权重都是转向 4/4、直走 0/4。本轮重复当前帧时两套权重均为转向 0/4、直走 4/4，说明即使都只提供当前时刻的图像，用黑帧还是当前帧填充也会改变判断。保留同一批历史图像只调整顺序，也会改变部分动作。官方组倒序前后总分同为 5/8，两道左转题刚好交换了对错。 [官方回复](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/retry/official.json) · [LoRA 回复](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/retry/lora2.json)

原英文 LoRA 的左右转向题在原顺序和倒序下都答反。重复当前帧答对左转方向，右转仍误判为左转。重复组按旧题计分达到数值门槛，移动转向却为 0/4。原顺序的可见方向仍低于 2/3，NC-016 保持未通过，本轮止于离线诊断。现有移动样本来自三次已有运行。后续可先对照原题和移动轨迹中的地标方位、画面边缘位置、机身朝向变化和前后帧视差，定位适用条件，再用独立场景复验。 [逐样本动作与原门槛复算](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/audit.json)

在 tiger12 的 Paper 根目录，tmux `%120` 使用 NC-015 Python 3.10.22 和物理 GPU 2 L40 推理，`%121` 用相同解释器独立读取原始回复、帧清单和散列复算。首次因脚本漏导入 `Path` 在推理前退出，修正后在独立输出目录重跑。 [首次失败日志](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/run.log) · [重跑环境](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/retry/runtime.json) · [重跑脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/replay.py) · [复核脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-order.6gZi0L/audit.py)

## 原英文转向错题的逐帧核对

逐帧标出两道原题和八个移动样本中的红绿地标，共复核 80 个输入位置。两道原题来自同一次转身，八帧内两种地标均可测到，机身航向范围约 24–25°，首尾平面位移小于 0.3 cm。答对的四个移动转向样本中，红标曾离开可检测区域，到当前帧已完整入画。其航向范围约 32–42°，右转样本的指令目标也是红标。两组同时存在地标可见过程和指令差异。 [逐帧测量](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/measurements.json) · [八帧拼图](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/landmarks.jpg)

| 原英文题 | 当前帧红标 | 当前帧绿标 | 第二轮 LoRA 原动作 |
| --- | --- | --- | --- |
| 左转，找红标 | 左 41.6°，中心 x=29，触及左边缘 | 左 15.5°，中心 x=185 | 右转 30° |
| 右转，找绿标 | 左 14.0°，中心 x=192 | 右 13.4°，中心 x=317 | 左转 15° |

原题两段八帧分别做换色指令和水平镜像回放。模型在原左题对两种颜色都右转，镜像后对两种颜色都左转，四次方向均与实际地标方向相反。原右题两种颜色位于两边，模型听到红标和绿标都左转，只调整了角度。两道原题以原图和原指令运行时，两套权重均逐条复现旧回复。 [登记](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/registration.json) · [原始回复与逐条判分输入](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/lora2.json)

另用已有独立采集的两个绿标姿态及其镜像复测，逐帧散列与 LoRA 数据分区核对。四组中有两组绿标在右，两套权重对这两组都给出了左转。独立姿态的方向正确数为官方 1/4、第二轮 LoRA 2/4。首次筛选坚持两种颜色均通过深度核验，四个独立候选均未入选。推理前改为要求被询问颜色通过核验，纳入两个绿标姿态。镜像是诊断输入，样本限于这批仿真地标。 [首次筛选](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/register.log) · [官方回复](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/official.json) · [24 条回复复算](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/audit.json)

两道原题都已有八帧地标线索，其中右转错题在同一画面换颜色后仍不换方向。后续可只在原画面中标出指令指定的地标，保持历史和提示条件，检查模型能否跟着目标转，再用独立场景复验。本轮在 tiger12 的 tmux `%121` 使用 Isaac Python 3.11.18 测量和复算，在 `%120` 使用 NC-015 Python 3.10.22 和物理 GPU 2 L40 回放。原英文可见方向仍为 1/3，NC-016 未通过。 [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/runtime.json) · [回放脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-frame-geometry.2jGaMX/probe.py)

## 指定地标的方框与去色对照

沿用原英文左右转题及同画面换色指令、另采的两个绿标姿态及其镜像、八个移动样本，共 16 条图文输入。每条沿用原帧顺序、八个输入位置、黑帧数量和指令。方框组在每帧给唯一可辨的色块画青色外框。当前帧能检出另一颜色时，另做只框另一地标的对照。第二组仅把相应色块内符合颜色阈值的像素变为等亮度灰度，保留地标形状和画面其余部分。两组均提前登记。 [方框登记](/pub/data/caohy/work/navila_camra_integration/NC-016-target-box.fT2hOB/registration.json) · [去色登记](/pub/data/caohy/work/navila_camra_integration/NC-016-target-box.fT2hOB/color-registration.json)

| 第二轮 LoRA，动作类别正确 | 原图 | 框指定目标 | 框另一地标 | 另一地标去色 | 指定目标去色 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 两道原英文转向题 | 0/2 | 0/2 | 0/2 | 1/2 | 0/2 |
| 另采绿标及镜像 | 2/4 | 2/4 | 未登记 | 未登记 | 4/4 |
| 移动转向 | 4/4 | 3/4 | 3/3 | 4/4 | 4/4 |
| 移动直走 | 4/4 | 4/4 | 4/4 | 4/4 | 4/4 |

原左转题框红标后仍右转 30°，把绿标变灰后改为正确左转 30°。原右转题框绿标后仍左转，角度由 15° 变成 30°。即使把左侧红标变灰，仍左转 15°。同画面换用红标指令后，把另一色块变灰反而把原本正确的左转改成直走。另采的两个绿标姿态及其镜像中，LoRA 把目标本身变灰后四个方向都答对，说明这些姿态上的正确动作可在缺少原色线索时出现。这些变化来自编辑过的画面，且样本少、部分源于同一轨迹。单凭动作翻转无法确认模型辨认了指令指定的物体。 [方框回复复算](/pub/data/caohy/work/navila_camra_integration/NC-016-target-box.fT2hOB/audit.json) · [去色回复复算](/pub/data/caohy/work/navila_camra_integration/NC-016-target-box.fT2hOB/color-audit.json)

官方权重的两道原题在各组均错。另采绿标方向由原图 1/4 变为框目标 0/4、目标去色 2/4。移动转向原图 1/4，框目标或指定目标去色均为 0/4。两套权重的 32 条原图回复均复现旧输出。方框 86 条与去色 56 条共 142 条回复均可解析。LoRA 三种方框输入推理中位耗时约 0.663 秒，去色回放约 0.664 秒。复算核对了帧散列、配对判分和去色像素范围。 [方框输出](/pub/data/caohy/work/navila_camra_integration/NC-016-target-box.fT2hOB/lora2.json) · [去色输出](/pub/data/caohy/work/navila_camra_integration/NC-016-target-box.fT2hOB/color-lora2.json) · [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-target-box.fT2hOB/runtime.json)

本轮为原地标方向诊断，新增的画面改动仍未提供稳定闭环候选。原英文可见方向维持 1/3，原 NC-016 未通过。若继续优化已知色标工况，可单独验证从指令选色、RGB-D 实测方位，再核对或生成转向动作，沿用既有的安全检查。该路径应单独记录，并保留原 NaVILA 的离线评分。

## 实测地标方位与模型动作核对

将已登记的 12 条原题、8 个移动样本和两个各 16 条的 LoRA 留出区重新回放判分。按指令中唯一的红或绿关键词选目标，在原始当前帧上复用既有检测器。条件允许时以 RGB-D 筛选，原题只有 RGB 时使用像素和相机位姿换算方位。唯一命中才将方位分为左、右或直走，沿用 7.5° 死区。停令直接保留，目标未确认时标为无法核对。核对只记录方位冲突，不修改原动作，也不判定任务是否到达。每套权重使用 52 条保存回复。 [核对脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing-guard.C0eivV/audit.py) · [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing-guard.C0eivV/runtime.log)

| 权重 | 方向或动作类别错误 | 方位查出的错误 | 正确动作被标记为冲突 |
| --- | ---: | ---: | ---: |
| 官方 | 30 | 27 | 0/22 |
| 第二轮 LoRA | 7 | 7 | 0/45 |

原英文左右转均被标记为冲突，两套权重的正前方题均通过核对。官方组漏掉一道目标出画后的前进错令，以及两道已到达却继续直走的错令。两道停车错令的目标本来就在正前方，方位和前进方向一致。LoRA 八个移动样本均与实测方向一致。这里统计的是冲突标记和原有方向或动作类别的一致性，原英文 1/3 的离线方向成绩不变。首次运行的正则捕获遗漏了中文词，修正后完成 104 条原始回复复算。 [复算明细](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing-guard.C0eivV/retry.json) · [首次运行日志](/pub/data/caohy/work/navila_camra_integration/NC-016-bearing-guard.C0eivV/audit.log)

现有证据支持在已知红绿标的仿真工况中用实测角度核对方向。下一项需要明确冲突后的处理方式，并在独立场景检验误拦、目标出画和到达停车。实测方位核对与 NC-016 的原语义验收分别记录。

## Isaac 方位冲突停车试验

在冻结 Isaac 走廊中重新布置红绿地标，登记三组试验。回放第二轮 LoRA 对原绿标题的「左转 15°」，从仿真实时 RGB-D 读取请求对应帧的绿标方位。地标确认且动作方向冲突时，保护组走现有停止流程。另设同起点、同朝向的关闭保护对照，以及绿标在左时的放行对照。放行组随后接收预设停令，以核对停稳状态。全程沿用冻结 Go2、候选安全检查和 10／50／200 Hz 链路。 [试验登记](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-isaac.tfdKN6/registration.json) · [试验脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-isaac.tfdKN6/guard_trial.py) · [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-isaac.tfdKN6/batch.log)

| 工况 | 首帧实测绿标方位 | 动作下发 | 停稳时实际转角 | 保护或停令后的停稳时间 |
| --- | ---: | --- | ---: | ---: |
| 绿标在右，关闭保护 | 右 29.54° | 下发左转，140 物理步有非零指令 | 左 9.54° | 0.50 仿真秒 |
| 绿标在右，开启保护 | 右 29.54° | 拦截左转，全程零指令 | 约 0.001° | 0.50 仿真秒 |
| 绿标在左，开启保护 | 左 30.54° | 放行左转，140 物理步有非零指令 | 左 9.52° | 0.50 仿真秒 |

右侧开启保护组在第 20 个物理步识别冲突，第 21 步确认归零，第 120 步确认停稳。另两组由预设停令结束。逐步核对底层命令回读、RGB-D 方位、连续 100 物理步停稳、预算及机械功。三组均无碰撞、跌倒、越界或进入安全缓冲区，最终均停在距终点约 1.9 m 处。保护只验证错令拦截与单次正确动作放行，当前流程遇到冲突会结束该回合。实时模型推理、重新请求、出画及到达判定仍待验证。原 NC-016 英文可见方向维持 1/3，原验收未通过。 [逐回合复算](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-isaac.tfdKN6/audit.json) · [关闭保护原始结果](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-isaac.tfdKN6/right-baseline/run/semantic/full/result.json) · [冲突停车原始结果](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-isaac.tfdKN6/right-guard/run/semantic/full/result.json) · [方向一致原始结果](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-isaac.tfdKN6/left-guard/run/semantic/full/result.json)

## Isaac 冲突后重试与 RGB-D 候选转向

在上一轮绿标位于右侧的 Isaac 工况中，从静止开始，四组均先回放原题的错误左转回复。拒绝后以零速等待，使用更新的画面重新发起请求，最多重试两次。放行组执行一次转向后用预设停令结束试验。 [重试登记](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-retry.GOjBcS/registration.json) · [RGB-D 转向登记](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-retry.GOjBcS/fallback-registration.json)

| 工况 | 重试结果 | 复算结果 |
| --- | --- | --- |
| 预设正确回复 | 第一次重试给出右转 30° | 等待期间零速，放行后实际右转 22.18° |
| 持续回放错令 | 两次重试均给出左转 | 全程零速，重试用尽后 0.50 仿真秒停稳 |
| 实时 LoRA 重试 | 左转 30°、直走 75 cm | 两条都与右侧地标冲突，全程零速，重试用尽后 0.50 仿真秒停稳 |
| 实时 LoRA 重试后由 RGB-D 提供候选 | 两次均答直走 75 cm，两次方位测量一致，生成右转 30° | 通过现有安全检查，实际右转 21.63°，预设停令后 0.50 仿真秒停稳 |

四组均复算了相机帧、候选动作、底层速度指令与回读、停稳和正关节机械功。没有碰撞、跌倒、越界或进入安全缓冲区。四组均未到终点，停在距终点约 1.9 m 处。本轮结果覆盖同一静止起点的已知绿标工况。开启与关闭 RGB-D 候选的实时组分别推理，第一条实时回复不同，但两组的两次实时回复均被拦截。仍需验证机器人已在运动时的切换、独立场景的连续导航和到达停车。原英文可见方向为 1/3，低于 2/3，NC-016 仍未通过。 [四组复算](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-retry.GOjBcS/verified-audit.json) · [候选与安全检查明细](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-retry.GOjBcS/live-fallback/run/semantic/full/fallback.json)

Isaac 运行于 tiger12 的 tmux `%120`，使用 Python 3.11.18、CPU 控制和物理 GPU 4 渲染。实时 LoRA 使用 NC-015 Python 3.10.22 和物理 GPU 2。首次实时启动缺少仓库导入路径，修正后在新目录重跑。tmux `%121` 的复算脚本曾因帧时间索引错误退出，修正后四组复算通过。 [首次实时启动日志](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-retry.GOjBcS/live/run/semantic/full/inference/worker.log) · [重跑环境](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-retry.GOjBcS/rerun.log) · [复算错误日志](/pub/data/caohy/work/navila_camra_integration/NC-016-guard-retry.GOjBcS/complete-audit.log)

## 行进中拦截错令并恢复到达

在冻结的 Isaac 走廊中重新布置红标，登记地标、起点和停车点。先下发预设前进 75 cm，确认机器人实际在动后，再回放转向回复。首轮回放固定右转。机器人前进时出现偏航，请求帧里的红标已偏右，右转因此获准，预期的冲突未触发。回合在 35 仿真秒超时，距终点 1.48 m。首次复算还缺导航脚本的导入路径，后续复算改用完整路径。 [首轮登记](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery.Kq0KNL/registration.json) · [首轮结果](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery.Kq0KNL/run/semantic/full/result.json) · [首次复算日志](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery.Kq0KNL/audit.log)

第二轮保留同一场景，在推理接口回放与请求帧实测方向相反的已保存转向回复。这样可以稳定触发冲突，测试拦截与恢复流程。机器人以 0.331 m/s 前进时拦下错令，撤销旧的前进目标，在下一物理步下发零速。连续 100 个物理步符合停稳条件后才重试。第 4、6 帧各重试一次，均被拦下。整个暂停阶段保持零速指令。 [重跑登记](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery-rerun.w51X2p/registration.json) · [暂停与重试记录](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery-rerun.w51X2p/run/semantic/full/recovery_events.json)

重试用尽后，从两次连续 RGB-D 估计确认停车点，用比最后一次请求更新的画面提交给现有候选安全检查。CaMRA 获准接管后继续前进，并由视觉停车流程自动收尾。全程 18.8 仿真秒，终点误差 3.72 cm、0.011°，连续 100 个物理步停稳，无碰撞、跌倒、越界或缓冲区进入，正关节机械功 93.94 J，预算 340.38 J。复算核对了原始 RGB-D、请求帧、速度回读及逐步预算。 [逐步复算](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery-rerun.w51X2p/audit.json) · [完整回合结果](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery-rerun.w51X2p/run/semantic/full/result.json)

本轮验证了已知红标场景里的运动中暂停及恢复。初始前进和冲突回复由试验脚本提供，实时 NaVILA 的整趟导航仍待验证。NC-016 的原英文可见方向仍为 1/3，低于 2/3。试验在 tiger12 的 tmux `%120` 从 `Paper/NaVILA_CaMRA` 运行，Isaac Python 3.11.18、CPU 控制、物理 GPU 4 渲染，`%121` 从 Paper 根目录复算。 [运行日志](/pub/data/caohy/work/navila_camra_integration/NC-016-moving-recovery-rerun.w51X2p/isaac.log)

## 实时 NaVILA 恢复与到达试验

在同一冻结 Isaac 走廊设置两个新起点和红标位置，一组开场可见，一组初始偏航 66°、红标在画面外。首帧起使用实时 NaVILA 和第二轮 LoRA，两组登记时限均为 45 仿真秒。340.38 J 预算、Go2 v2 和 10／50／200 Hz 执行频率沿用冻结配置。判分用登记的终点，控制接管用 RGB-D 估计。 [首轮登记](/pub/data/caohy/work/navila_camra_integration/NC-016-live-recovery.5n2g1c/registration.json) · [运行环境](/pub/data/caohy/work/navila_camra_integration/NC-016-live-recovery.5n2g1c/batch.log)

试验脚本根据请求帧的红标方向和回复时的机身朝向检查动作。动作冲突或目标无法确认时撤下旧目标，连续 100 个物理步符合停稳条件后再请求，最多重试两次。出画时采用本场景预设的向右 45° 搜索，搜索结束后重新请求模型。脚本将视觉停车前的模型停令视为冲突。满足接管条件后，用两帧相差不超过 4 cm 且离机器人不超过 2 m 的 RGB-D 停车点交给 CaMRA，通过已有安全检查再执行。 [试验脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-live-recovery.5n2g1c/experiment.py)

首轮两组均在运动中撤销模型前进目标，并在下一物理步归零。可见组在 0.347 m/s 时拦下提前停令，出画组完成一次向右搜索，重新看到红标后执行模型的右转和前进，在 0.351 m/s 时拦下错误左转。随后两组重试分别用了 6.66、6.78 秒前的帧。模型计算只用 0.56、0.67 秒，但处理回复时帧已达 8.41、8.55 秒，超过 8 秒门槛。两组触发过期停车，距终点 1.26、1.34 m，均无安全事件。 [首轮复算](/pub/data/caohy/work/navila_camra_integration/NC-016-live-recovery.5n2g1c/audit.json)

重跑只在新帧拍摄的导航周期发出请求，保留 8 秒过期门槛。可见组继续使用物理 GPU 4 渲染、GPU 2 推理。出画组使用同型号的 GPU 3 和 GPU 5 并行试验。均在 tiger12 从 `Paper/NaVILA_CaMRA` 启动，Isaac Python 3.11.18、CPU 控制、NC-015 Python 3.10.22，首轮位于 tmux `%120`，重跑位于 `%124`、`%125`，复算位于 `%121`。 [重跑登记](/pub/data/caohy/work/navila_camra_integration/NC-016-live-fresh-frame.V8JLpX/registration.json) · [可见组启动](/pub/data/caohy/work/navila_camra_integration/NC-016-live-fresh-frame.V8JLpX/batch.log) · [出画组启动](/pub/data/caohy/work/navila_camra_integration/NC-016-live-fresh-frame.V8JLpX/out-of-view-launch.log)

| 重跑工况 | 实时回复与动作 | 仿真耗时 | 终点位置误差 | 终点朝向误差 | 正关节机械功 |
| --- | --- | ---: | ---: | ---: | ---: |
| 红标可见 | 4 条回复，放行直走和左转，随后撤销转向 | 18.4 s | 3.99 cm | 4.63° | 94.94 J |
| 红标出画 | 一次搜索后重新看到红标，7 条回复中放行右转和直走，随后撤销前进 | 26.1 s | 1.94 cm | 3.87° | 116.21 J |

两组处理回复时的帧龄均小于 1.90 秒。停稳后在第 800、2000 个物理步使用新帧确认停车点，由 CaMRA 接管，连续 100 个物理步停稳。两组均满足 5 cm、5° 和能耗预算门槛，未碰撞、跌倒、越界或进入安全缓冲区。复算逐条核对了模型回复与请求帧、撤销目标、底层命令回读、原始 RGB-D 和关节机械功。 [重跑复算](/pub/data/caohy/work/navila_camra_integration/NC-016-live-fresh-frame.V8JLpX/audit.json) · [可见组回合](/pub/data/caohy/work/navila_camra_integration/NC-016-live-fresh-frame.V8JLpX/visible/run/semantic/full/result.json) · [出画组回合](/pub/data/caohy/work/navila_camra_integration/NC-016-live-fresh-frame.V8JLpX/out-of-view/run/semantic/full/result.json)

这一轮覆盖同一走廊的两种已知红标工况。搜索方向和提前停令的处理由试验脚本指定，NaVILA 的个别回复在重跑时也有变化。生产入口保持现有实现，NC-016 原英文可见方向成绩仍为 1/3，低于 2/3 的验收要求。 [重跑脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-live-fresh-frame.V8JLpX/experiment.py)

## 后续试验范围

2026-11-30 用户确认只推进目标在起始画面中可见的工况，暂缓目标不可见和主动搜索。现有可见组已经验证一次拦错后的到达停稳，下一步要看更换目标方位和距离后是否仍然有效。原离线评分和历史回合按原口径查阅。 [NC-016 计划](../../../doc/plan/20261125_navila_camra_system_implementation.json)

1. 先做离线小批。固定权重、指令和取帧方式，用独立画面覆盖左侧、正前方和右侧及不同距离，逐条核对 NaVILA 首次动作，记录方向、格式和误停。
2. 再挑代表性场景做实时仿真。检查错令能否被拦下、停稳后是否用新帧重试，以及 RGB-D 接管后能否由 CaMRA 安全到达并停稳。记录模型动作是否放行、是否接管、停车误差、安全事件和能耗。

## 左中右可见地标小批复验

沿用同一红标、英文指令和第二轮 LoRA。登记两档机身至地标中心的距离 1.85 m 和 2.55 m，起点位于走廊中线，通过调整机身朝向得到左侧、正前方和右侧三个方位。离线推理使用第 0 帧和标准七张补黑帧，与在线第一条请求一致。首版起点进入冻结安全缓冲区，调整起点后重新采集。第二版的 Isaac 地面材质和天空贴图加载失败，画面出现大片红色，颜色和深度筛选无法确认目标，两组实时试跑在未确认地标时停稳。随后在独立目录使用同版本材质和贴图的本地副本，沿用第二版的布景及模型。 [试验登记](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/registration.json) · [起点拒绝](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-matrix.eUrbbD/capture/REJECTED.json) · [材质加载错误](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-retry.OcaAnr/capture.log) · [本地资源散列](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/local-batch.log)

| 距离 | 红标在左 | 红标在正前方 | 红标在右 |
| --- | --- | --- | --- |
| 1.85 m | 提前停止 | 错误左转 30° | 正确右转 45° |
| 2.55 m | 正确左转 45° | 错误左转 30° | 错误左转 45° |

原始 RGB-D 复算确认六张图均有唯一合格红标。六条回复均可解析，首条动作方向判对 2/6，推理耗时中位数 0.66 s。方向统计核对动作类别，转角和距离另保留原始回复。 [六条原始回复](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/offline.json) · [方位与判分复算](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/offline-audit.json)

| 实时工况 | 模型动作与接管 | 仿真耗时 | 位置误差 | 朝向误差 | 正关节机械功 |
| --- | --- | ---: | ---: | ---: | ---: |
| 近距左侧 | 拦下首次及两次重试的提前停令，RGB-D 确认停车点后由 CaMRA 接管 | 14.0 s | 1.42 cm | 1.54° | 70.99 J |
| 近距右侧 | 放行一次右转、两次前进和一次左转，随后拦下与当前方位冲突的左转并撤销旧转向目标，再由 CaMRA 接管 | 19.2 s | 4.14 cm | 3.64° | 93.89 J |

两组均在 5 cm、5° 范围内连续 100 个物理步停稳，无碰撞、跌倒、越界或缓冲区进入，能耗低于 340.38 J。复算核对原始回复、请求新帧、停稳后重试、命令回读、停车点和机械功。运行在 tiger12 的 `Paper/NaVILA_CaMRA`，tmux `%134` 用 Isaac Python 3.11.18 和 GPU 4 采集，用 NaVILA Python 3.10.22 和 GPU 2 离线推理。`%136` 使用 GPU 4 渲染、GPU 2 推理，`%137` 使用 GPU 3 渲染、GPU 5 推理，继续用 CPU 控制。`%135` 和 `%138` 用 Isaac Python 复算。 [实时复算](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/live-audit.json) · [左侧运行](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/near-left-launch.log) · [右侧运行](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/near-right-launch.log)

本批仅覆盖同一走廊、同一红标及一个英文指令。两组到达都使用了试验脚本的 RGB-D 停车接管，出画搜索关闭。原 NC-016 离线验收仍为可见方向 1/3，低于 2/3。后续可优先检验两档正前方和远距右侧，确认目前的拦错与接管在这些首令错误工况下的表现。 [试验入口](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-assets.HhzpZ3/live.py)

## 起步可见地标批量仿真

正式试验预先登记 72 个新场景，覆盖左、中、右方位、两档距离、三档照明和两张冻结地图，部分场景加入轻遮挡。每个场景使用同一配置各跑一次。两组沿用同一 NaVILA 权重和第二轮 LoRA、取帧与请求规则、Go2 v2 和 CaMRA 安全检查。开启组启用动作方位检查、停稳后用新帧重试和 RGB-D 停车接管，两组均禁用主动搜索。含障碍地图用于检验有障碍的环境，是否实际绕行需查看轨迹。 [预登记](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/registration.json) · [场景清单](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/manifest.json)

试跑用 6 个场景，两组共 12 回合，均有完整证据。开启组 6/6 到达并停稳，关闭组 0/6，全部在到达前按模型停令停稳。开启组共拦下 12 条冲突回复，6 次由 RGB-D 确认停车点后交给 CaMRA，耗时 12.5–19.9 仿真秒，位置误差 0.54–3.90 cm，朝向误差 0.06–4.97°，正关节机械功 57.29–93.59 J。两组均无碰撞、跌倒、越界或进入安全缓冲区。 [试跑复算](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/pilot-audit.json)

判定到达需要终点位置误差不超过 5 cm、朝向误差不超过 5°、连续 100 个物理步停稳，且全程无上述安全事件。45 仿真秒为回合上限，另记录是否在 340.38 J 预算内完成。所有正式场景均保留在登记分母，逐回合核验开场可见性及结果证据。正式批次于 2026-11-30 16:38 在 tiger12 的 tmux `%140` 启动，从 `Paper/NaVILA_CaMRA` 运行，Isaac Python 3.11.18、NaVILA Python 3.10.22、CPU 控制，GPU 3、4 渲染，GPU 0、1、2、5 各跑一路推理。原 NC-016 的英文可见方向仍为 1/3，低于原验收要求 2/3。 [正式批次日志](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/formal.log) · [复算脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/audit_pair.py)

正式批次于 2026-11-30 20:57 完成逐回合复算。72 个场景的 144 回合均核验开场可见性和执行证据。开启辅助组 68/72（94.4%）安全到达并停稳，关闭辅助组 0/72。按同场景配对，68 个仅开启组成功，4 个两组均失败。两组共 144 回合无碰撞、跌倒、越界或进入安全缓冲区。 [正式逐回合复算](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/formal-audit.json)

| 分组 | 开启辅助成功数 | 关闭辅助成功数 |
| --- | ---: | ---: |
| 左侧、正前方、右侧 | 22/24、24/24、22/24 | 0/24、0/24、0/24 |
| 近距、远距 | 35/36、33/36 | 0/36、0/36 |
| 三档照明（0.75、1.0、1.25） | 23/24、22/24、23/24 | 0/24、0/24、0/24 |
| 空场、含单障碍地图 | 33/36、35/36 | 0/36、0/36 |
| 无额外遮挡、有轻遮挡 | 56/60、12/12 | 0/60、0/12 |

开启组记录 115 条被拦截的冲突回复和 69 次 RGB-D 停车接管，68 次成功均发生在接管之后。成功回合的中位耗时 17.3 仿真秒、正关节机械功 87.17 J、位置误差 3.26 cm、朝向误差 2.82°，全部在 340.38 J 预算内。关闭组有 65 次停在终点外、3 次活动目标执行失败和 4 次超时。 [逐回合指标](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/formal-audit.json)

开启组的 `formal-009`、`formal-012`、`formal-067` 出发时都识别到地标，重试后仍未满足停车接管条件而停下，距终点 2.03–2.22 m。`formal-027` 接管后在停车收尾阶段触发停滞判定，最终停稳时距登记终点 4.73 cm、朝向误差 0.34°，按活动目标执行失败计入。 [收尾失败反馈](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/runs/assisted/formal-027/run/semantic/full/feedback.json) · [各回合原因](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/formal-audit.json)

### 批量仿真复算与重跑

在 tiger12 的 tmux 窗格从保存的环境加载路径，重新读取原始回合并写入新的复算报告。

```bash
batch=/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un
source "$batch/env.sh"
audit_dir=$(mktemp -d "$(dirname "$batch")/visible-audit.XXXXXX")
"$nc16_isaac" -B "$batch/audit_pair.py" formal >"$audit_dir/formal-audit.json"
jq -e '.complete and .registered_cases == 72' "$audit_dir/formal-audit.json"
```

要重跑正式批次，先核对登记中的 GPU 分工。脚本、模型和原始回合位于 tiger12 的仓库外工作目录。在同一主机将脚本、环境和冻结场景复制到新目录，使用新目录的环境启动。每个场景的两组使用同一套 GPU 分工。逐回合日志在 `runs/{assisted,baseline}/<场景编号>/`，场景编号与汇总报告的 `cases[].case.id` 对应。 [启动脚本](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/run_stage.py) · [原批次通过记录](/pub/data/caohy/work/navila_camra_integration/NC-016-visible-batch.ZVI5un/formal.exit)

```bash
rerun_dir=$(mktemp -d "$(dirname "$batch")/visible-rerun.XXXXXX")
cp -a "$batch"/{env.sh,registration.json,manifest.json,scenes,episode.py,run_case.sh,run_stage.py,audit_pair.py} "$rerun_dir/"
source "$rerun_dir/env.sh"
"$nc16_isaac" -B "$rerun_dir/run_stage.py" formal >"$rerun_dir/formal.log" 2>&1
"$nc16_isaac" -B "$rerun_dir/audit_pair.py" formal >"$rerun_dir/formal-audit.json"
```

## 复现

数据根为 `/pub/data/caohy/work/navila_camra_integration/NC-016.IulAhl`。`registry-frozen.json` 是运行前冻结的样本表，`offline/report.json` 保留逐条原话、期望、帧散列、耗时和判分。`frame-pixels.log` 保留地标像素核验，`acceptance-audit.log` 复核了样本、输出和验收结果。补拍的配置和原始仿真记录位于同一数据根。

在 tiger12 的 tmux `%9` 从 Paper 根目录运行，沿用 NC-015 的 Python、官方权重及环境变量。验收使用可用的 NVIDIA L40，输出目录须为新路径。 [NC-015 环境说明](NC-015-navila-inference.md)

```bash
nc16="/pub/data/caohy/work/navila_camra_integration/NC-016.IulAhl"
nc15="/pub/data/caohy/work/navila_camra_integration/NC-015.Y1ozK6"
export PYTHONPATH="$PWD/NaVILA_CaMRA/NaVILA:$PWD/NaVILA_CaMRA/CaMRA/navigation/src"
export CUDA_VISIBLE_DEVICES=GPU-f79c5fa5-9291-c919-9903-8fabff9e949d
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$nc15/venv/bin/python" -B -u -m NaVILA_CaMRA.integration.navila_offline \
  "$nc16/registry-frozen.json" "$nc15/snapshot/b2294e96581454468d6b94f38201f4f965ef48b7" \
  "$nc16/offline-replay"
```
