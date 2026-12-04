# NC-027 离线语音入口与停车

英语语音由 Whisper tiny.en 在 tiger12 的 CPU 上本地转写，转写文本进入现有 NaVILA 文字请求。使用 Python 3.11.18、Transformers 5.22.1 和 PyTorch 2.7.0+cu128。本机只有音频播放端点，输入使用预先录制或生成的 WAV 文件。本轮用 eSpeak NG 1.51 合成英语样本。

模型来源为 `openai/whisper-tiny.en`，修订 `87c7102498dcde7456f24cfd30239ca606ed9063`，`model.safetensors` 的 SHA-256 为 `db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad`。公开模型文件下载到本地，识别时只从本地加载。 [模型来源](https://huggingface.co/openai/whisper-tiny.en/tree/87c7102498dcde7456f24cfd30239ca606ed9063) · [全部文件散列](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/download.log)

## 输入和停车

使用原图文入口 `NaVILA_CaMRA.integration.semantic_isaac`，保留场景与模型参数。语音模式另加 `--speech-weights <本地模型目录>`。录音采用单声道、16 kHz、16 位 PCM WAV。

- `--voice-instruction <录音>` 在首个图文请求前转写。空白、缺失、损坏或低分的录音走零速停车流程。判定阈值采用平均 token 对数概率 ≥ −1.0，并要求完整结束、文本非空。该分数仅用于筛查，实测仍有误识别。
- `--voice-navigation-vocabulary` 给原 Whisper 提醒走廊、地标和停车相关词汇。场景启用视觉停车且参考指令为本次登记的直走红标半米停车表达时，自动启用提示并检查实际转写。匹配失败时记录 `unclear_red_marker_parking`，按 `voice_input_invalid` 停车。通过检查后，NaVILA 接收 Whisper 的实际转写。
- `--voice-stop <专用停车录音路径>` 用于运行中的一次停车。每轮使用新路径，录制端先写完临时文件，再原子改名发布到该路径。下一个导航边界发现输入后锁存停车，取消待处理的动作请求，并按原控制规则确认停稳。停车录音在动作终止后转写入日志。
- `speech.json` 保存场景参考文字、实际送入的文字、录音路径、转写起止时间和识别结果。停车生效步、零速步和停稳步可从 `goals.json`、`substeps.json` 与 `result.json` 核对。

## 验收

| 开发回合 | 验证结果 |
| --- | --- |
| 语音输入 | `Walk straight ahead.` 与录音转写一致，进入首个 NaVILA 请求。执行中发布停车录音，第 220 步锁存停车并忽略同轮导航回复，第 221 步下发零速，第 370 步确认停稳。 |
| 人工输入同一句话 | 首个 NaVILA 请求文本与语音回合一致。第 220 步锁存停车，第 221 步下发零速，第 361 步确认停稳。两轮的 NaVILA 动作不同，此项核验共用输入接口和停车优先级。 |
| 静音输入 | 记为 `insufficient_audio`，第 0 步请求停车，未发送图文请求，第 100 步确认停稳。缺失文件在离线检查中返回 `unreadable_audio`。 |

139 项集成测试通过。离线检查中 `Stop.` 和 `Please stop.` 均正确转写，`Stop now.` 被听成 `Stop down.`，`Go to the red marker.` 被听成 `Go to the landmark.`。保留这两条误识别并按录音来源核对。专用停车录音到达时先停，转写用于记录。当前证据来自合成 WAV 和 Isaac 开发走廊，覆盖语音接入、失败处理和停车优先级。 [语音回合](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/live-normal/semantic/full) · [人工文字回合](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/live-text/semantic/full) · [静音回合](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/live-silence/semantic/full) · [离线样本结果](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/clips.log) · [停车样本结果](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/stop-variants.log) · [集成测试](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/pytest.log)

Isaac 在 tiger12 的 tmux `%4` 从仓库的 `NaVILA_CaMRA` 目录执行。资源核对、离线样本和集成测试在 `%7` 执行。任务 28 将按登记场景进行语音和文字配对，覆盖同义改述、转写错误和运行中停令，分别记录识别、动作和执行结果。 [语音运行命令](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/live.sh) · [文字运行命令](/pub/data/caohy/work/navila_camra_integration/NC-027.qpLjHL/text.sh)
