# NC-015 NaVILA 独立推理

在 `tiger12.ios.ac.cn` 上用独立 Python 3.10.22 进程运行官方 `a8cheng/navila-llama3-8b-8f`，权重修订为 `b2294e96581454468d6b94f38201f4f965ef48b7`，上游源码为 `76b98f233dd0fff05dfcd69435eec6740febff9d`。运行前核对 6 个权重文件的 SHA-256。Isaac 仍使用 NC-002 登记的环境。 [推理入口](../navila_inference.py) · [官方权重](https://huggingface.co/a8cheng/navila-llama3-8b-8f)

推理选用 NVIDIA L40，依赖包括 PyTorch 2.3.0、torchvision 0.18.0、Transformers 4.37.2、FlashAttention 2.5.8 和 DeepSpeed 0.9.5。完整版本见运行目录中的 `requirements-freeze.txt`。模型按 NaVILA 导航评估的 Llama 3 模板和贪心生成设置运行，最多生成 32 个 token。沿用官方 SigLIP 图像处理，把每张 512×512 RGB 图缩放、归一化后组成 `8×3×384×384` 的 FP16 张量。历史不足时在前面补黑帧，最后一张始终是当前画面。 [上游图文评估](../../NaVILA/evaluation/vlnce_baselines/navila_trainer.py#L159)

## 复现

验收在 tmux `paper-system-review:NC-015.0`（`%5`）从 Paper 根目录执行，权重下载和散列记录在 `%6`，集成测试及结果复核在 `%7`。从根目录运行以下命令，可指定同一台主机上可用的 L40。输出文件须为新路径。

```bash
nc15="/pub/data/caohy/work/navila_camra_integration/NC-015.Y1ozK6"
frames="/pub/data/caohy/work/navila_camra_integration/NC-014.amtelN/turn-camera/manual/full/frames.json"
export PYTHONPATH="$PWD/NaVILA_CaMRA/NaVILA:$PWD/NaVILA_CaMRA/CaMRA/navigation/src"
export CUDA_VISIBLE_DEVICES=GPU-1d7d27bd-886f-125b-83d8-607339dcb9d4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$nc15/venv/bin/python" -B -u -m NaVILA_CaMRA.integration.navila_inference \
  --weights "$nc15/snapshot/b2294e96581454468d6b94f38201f4f965ef48b7" \
  --frames "$frames" --frame-id 12 --task-id NC-015 --request-id corridor-replay \
  --instruction 'Walk along the corridor toward the red marker.' \
  --output "$nc15/result-replay.json"
```

离线回放直接使用帧清单的顺序和时间戳。调用方可为同一单调时钟下的实时帧传入 `--max-frame-age-s`。响应保留模型原文，动作缺参数时记录 `invalid`，超过截止时间时记录 `stale` 并保留解析信息供追查。后续调用方仅可使用状态为 `valid` 的动作。

## 验收结果

使用任务 14 的 5 到 12 号帧和指令「沿走廊走向红色标志物」，模型回复 `The next action is move forward 75 cm.`，解析为 `forward`，距离 0.75 m。权重校验完成后的模型加载耗时 9.00 秒。最终一次图像预处理及推理耗时 0.84 秒，PyTorch 峰值分配显存 17.43 GiB，峰值保留显存 18.34 GiB。前一次对同一输入的推理耗时 1.31 秒，两次生成同一动作。

93 项集成测试通过，覆盖帧顺序、非法和过期回复以及修改后的权重拒绝。结果复核比对了官方权重身份、实际帧窗口和模型输出。单条样本用于验证链路，动作准确性由 NC-016 的固定样本评估。

原始证据保存在 `/pub/data/caohy/work/navila_camra_integration/NC-015.Y1ozK6/`，包括 `result-final.json`、`acceptance-audit.log`、`infer-final.log`、`pytest-final.log`、`ranges-resume.log` 及初次下载和依赖安装失败记录。
