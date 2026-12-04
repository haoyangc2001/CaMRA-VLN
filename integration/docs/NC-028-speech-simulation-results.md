# NC-028 语音仿真配对结果

## 首次配对运行

八轮均完成并可从原始记录复核。中途停令两轮通过，预先登记的原句及近义改述转写条件首次运行未达到。语音输入使用合成英文 WAV 和本地 Whisper tiny.en。相同场景用人工原文作为对照。 [试验登记](NC-028-speech-simulation-v1.md) · [八轮复核](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/audit-final.json)

| 回合 | 首次识别耗时（秒） | 首请求到处理（墙钟秒） | 最终坐标（m） | 距登记终点（m） | 终止原因 |
| --- | ---: | ---: | --- | ---: | --- |
| 原句文字 | — | 1.831 | (1.545, 0.005) | 7.424 | 超时 |
| 原句语音 | 0.661 | 1.682 | (2.125, −0.059) | 8.006 | 超时 |
| 改述语音 | 0.745 | 1.768 | (2.132, −0.058) | 8.013 | 超时 |
| 改述文字 | — | 1.636 | (2.132, −0.058) | 8.013 | 超时 |
| 地标文字 | — | 1.648 | (−7.406, 0.340) | 1.533 | 超时 |
| 地标语音 | 0.446 | 1.666 | (0.980, −0.053) | 6.862 | 超时 |
| 中途停令，语音启动 | 0.405 | 1.645 | (−7.557, 0.249) | 1.682 | 外部停令，已停稳 |
| 中途停令，文字启动 | — | 1.685 | (−7.557, 0.249) | 1.682 | 外部停令，已停稳 |

八轮都在第 20 步处理首条动作、第 21 步读回非零速度指令，间隔为 0.005 仿真秒。逐步记录中均无碰撞、跌倒、越界或缓冲区进入。六轮无外部停令的回合到第 6000 步超时，模型未发出停令。改述组两轮的速度指令记录逐字节一致，终点位置和朝向相同。地标组的第一条模型动作不同，文字轮左转 45°，语音轮前进 25 cm。两种输入各只有一次仿真，实际文本和行为可回查。 [批次日志](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/batch.log) · [逐轮索引](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/registration.json)

两条长指令均把 `stop` 转写成 `top`，改述还把 `corridor toward` 听错。短句 `Go to the red marker.` 被转成 `Go to the landmark.`。这些样本都通过了现有转写分数阈值并照原样进入 NaVILA 请求。人工输入正确原句和改述也没有到指定点停稳，图文导航本身仍存在终点判断问题。 [原句语音](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/normal-voice/attempt-001/semantic/full/speech.json) · [改述语音](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/paraphrase-voice/attempt-001/semantic/full/speech.json) · [地标语音](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/error-voice/attempt-001/semantic/full/speech.json)

两轮中途停令都在第二条图文请求发出后、回复生成前发布专用 WAV。第 220 步接收停令，取消该请求并忽略回复。第 221 步读回三轴零速，第 361 步达到连续 100 个合格样本。停令确认到停稳为 0.705 仿真秒。WAV 发布至仿真观察到文件为 1.708 和 1.722 墙钟秒。停车录音在收尾后分别用 0.355 和 0.364 秒转写为 `Stop!`。本轮验证的是专用文件入口和控制停车，不包含麦克风采集或语音关键词触发延迟。 [语音启动停车](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/stop-voice/attempt-001/semantic/full) · [文字启动停车](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/stop-text/attempt-001/semantic/full)

仿真在 tiger12.ios.ac.cn 的 tmux `%4` 从仓库 `NaVILA_CaMRA` 目录运行。复核在 `%7` 从仓库根目录执行。两处使用冻结环境 Python 3.11.18。原始数据保存在独立批次目录，每个槽位仅运行一次。 [启动脚本](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/run.sh) · [场景和回合脚本](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/run.py) · [复核脚本](/pub/data/caohy/work/navila_camra_integration/NC-028.VOOSdH/audit.py)

## 加提示后的转写复测

使用原始 WAV、同一 Whisper 权重和解码环境，只加导航词汇提示。原句和改述都正确听出了沿走廊朝红标走、提前半米停，耗时 0.61 和 0.59 秒。地标短句仍转写成 `Go to the landmark.`，红标视觉停车入口的指令检查会拒绝这句。独立停车录音仍识别为 `Stop!`。在 tiger12 的 tmux `%113` 从系统目录用 Python 3.11.18 运行，日志逐条保留提示前后的实际转写和匹配结果。 [复测脚本](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/verify_speech.py) · [离线结果](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/verify-speech.log)

## 原登记场景补跑

两条长句复用原配置和原始录音，用 `--voice-navigation-vocabulary` 补跑。两轮首个请求均携带真实转写，只与参考句相差逗号。NaVILA 都先左转 15°，第 40 个物理步接纳动作，第 41 步读回非零速度。全程均无碰撞、跌倒、越界或进入缓冲区。两轮均未收到模型停令，跑满 30 仿真秒后超时。 [运行登记](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/batch-registration.json) · [语音配对复算](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/audit-partial-002.json)

| 补跑回合 | 识别耗时（秒） | 首请求到处理（墙钟秒） | 最终坐标（m） | 位置误差（m） | 朝向误差（°） |
| --- | ---: | ---: | --- | ---: | ---: |
| 原句语音 | 0.611 | 3.275 | (1.717, −0.047) | 7.598 | 0.68 |
| 改述语音 | 0.619 | 3.256 | (1.744, −0.052) | 7.625 | 1.13 |

补跑两条长句与复核通过的六个原槽位共同满足原登记语音验收。它覆盖转写入链、误识别归因和中途停令。原登记场景的终点到达仍按各轮原始结果计分。补跑在 tiger12 的 tmux `%114` 以 Python 3.11.18 从系统目录执行。NaVILA 权重分到四张 L40，Isaac 在 Blackwell 渲染，控制在 CPU 上。复算在 `%112` 执行，同一入口的 142 项集成测试通过。 [补跑脚本](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/batch.py) · [复算脚本](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/audit_retest.py) · [集成测试](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/pytest.log)

## 启用视觉停车的补测

在同一走廊用原来的两条长句录音补测，将场景的 `visual_parking` 打开。两轮都由实时 NaVILA 接收 Whisper 转写并给出动作，随后由 RGB-D 在第 700 步接管停车。全程无碰撞、跌倒、越界或缓冲区进入。 [运行登记](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/batch-registration.json) · [最终复算](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/audit-retest.json)

| 回合 | 距登记终点（厘米） | 朝向误差（°） | 停令、归零、停稳的物理步 | 停稳时间（仿真秒） |
| --- | ---: | ---: | --- | ---: |
| 原句语音 | 1.61 | 0.65 | 3280、3281、3380 | 16.90 |
| 改述语音 | 1.63 | 1.39 | 3260、3261、3360 | 16.80 |

两轮都满足 5 厘米和 5° 的终点要求。复算从速度记录核对了停令后下一步归零和连续 100 步停稳。这两轮使用合成英文 WAV，覆盖本走廊的红标半米停车。 [原句记录](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/visual-normal/attempt-001/semantic/full/result.json) · [改述记录](/pub/data/caohy/work/navila_camra_integration/NC-028-retest.eKw81V/visual-paraphrase/attempt-001/semantic/full/result.json)
