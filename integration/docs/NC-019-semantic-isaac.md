# NC-019 Isaac 图文导航入口

从 `Paper/NaVILA_CaMRA` 在 tiger12 的 tmux 启动。固定样例沿用 NC-014 的相机和走廊，以及 NC-016 接近实验的起点和目标位置。推理使用 NC-015 的官方权重、图像处理和解码。 [固定样例](../configs/semantic_isaac_nc019_v1.json) · [模型环境](NC-015-navila-inference.md)

```bash
export PYTHONPATH="$PWD/..:$PWD/CaMRA/navigation/src:$PWD/CaMRA/navigation/scripts:$PWD/CaMRA/calibration/src"
export CUDA_VISIBLE_DEVICES=GPU-1d7d27bd-886f-125b-83d8-607339dcb9d4
export UNITREE_MODEL_DIR=/pub/data/caohy/unitree_model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES
export LD_LIBRARY_PATH="/pub/data/caohy/run/camra-tiger12-navigation/os-libraries/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nc15=/pub/data/caohy/work/navila_camra_integration/NC-015.Y1ozK6
nc19_run=$(mktemp -d /pub/data/caohy/work/navila_camra_integration/NC-019.XXXXXX)
/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python -B -u \
  -m NaVILA_CaMRA.integration.semantic_isaac integration/configs/semantic_isaac_nc019_v1.json \
  "$nc19_run/corridor" --device cpu --model-python "$nc15/venv/bin/python" \
  --weights "$nc15/snapshot/b2294e96581454468d6b94f38201f4f965ef48b7" \
  --model-gpu "$CUDA_VISIBLE_DEVICES" >"$nc19_run/corridor.log" 2>&1
```

相机每 100 个物理步取一帧。调度器在导航周期边界发布指令、当前帧号和历史帧清单，然后推进仿真。NaVILA 常驻在独立 Python 进程中，回复由下一个导航边界收取。第 0 步开始同一次回合的计时和计量，控制每 4 个物理步更新一次，导航每 20 个物理步更新一次。实际墙钟速度随仿真负载变化。 [运行入口](../semantic_isaac.py) · [推理进程](../navila_worker.py)

在输出的 `semantic/full` 下，`frames.json` 和 `rgb/` 记录图片与位姿，`inference/` 保存请求、帧窗口、模型原文和推理时间，`goals.json` 与 `feedback.json` 保存目标取舍和执行情况，其余逐步日志及 `energy.npz` 用于核对命令、时钟和机械功。以 `result.json` 中的状态核对回合结果。模型输出 `Stop` 后按实测速率确认停稳，并按场景登记的 5 厘米、5° 及安全条件核验是否成功。 [计时与记账](NC-004-task-accounting-v1.md)

## 实跑记录

首轮在推进第一个导航周期之后才发出请求，总延迟达 3.34 秒，超过任务 18 的 3 秒期限，仿真在第 140 步确认停稳。修正为先发后推进后，第二轮收到 45 条有效回复。两段左转都产生实测运动，第一段被第二段接替，第二段到达角度容差。43 个前进候选都被原有安全缓冲拦下。机器人未到终点，回合在 45 秒仿真时间超时。9000 个物理步、450 次导航更新和 9000 笔能耗账一一对应。在线与复算机械功均约 29.5491 J。 [首轮记录](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/live-1/semantic/full/result.json) · [第二轮复核](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/audit-live-2.log)

第二轮首帧红色标记在画面中间，四种英文措辞都让原模型左转 45°。转向后第 8 帧已看不到标记，三种措辞都让它前进 75 厘米。按当时实测位姿换算，第一次前进落点超出允许区域 0.017 米，后来典型落点超出约 0.48 米。实跑未发生碰撞、跌倒、越界或缓冲区进入。复核使用原场景、权重、足迹、δ 和终点评分。 [起步画面](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/live-2/semantic/full/rgb/0000.png) · [转向后画面](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/live-2/semantic/full/rgb/0008.png) · [措辞对照](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/prompt-comparison.json)

120 项回归测试通过，新增测试核验请求先发再推进，以及同一句 `Stop` 在终点内外对应的不同任务结果。实跑中模型没有发出停车指令，终点成功分支的核对来自构造的实测状态样本。 [回归日志](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/pytest-verified.log)

同一固定输入再次运行，复现 45 条回复、两段实测左转、43 次前进拒绝、离终点 1.611 米和 29.5491 J 的机械功。入口验收通过，两次走廊回合均计为超时。 [复跑结果](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/live-3/semantic/full/result.json) · [复跑复核](/pub/data/caohy/work/navila_camra_integration/NC-019.MNs0gB/audit-live-3.log)
