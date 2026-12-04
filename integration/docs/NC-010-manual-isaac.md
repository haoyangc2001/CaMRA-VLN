# NC-010 手工动作仿真入口

在 tiger12 的 tmux 中从 `Paper/NaVILA_CaMRA` 启动。示例固定使用走廊中线 `(-7, 0)`，依次前进 25 厘米、右转 30 度和停车。

```bash
export PYTHONPATH="$PWD/..:$PWD/CaMRA/navigation/src:$PWD/CaMRA/navigation/scripts:$PWD/CaMRA/calibration/src"
export CUDA_VISIBLE_DEVICES= UNITREE_MODEL_DIR=/pub/data/caohy/unitree_model
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES
export LD_LIBRARY_PATH="/pub/data/caohy/run/camra-tiger12-navigation/os-libraries/root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
run_dir=$(mktemp -d /pub/data/caohy/work/navila_camra_integration/NC-010.XXXXXX) &&
  /pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python -B -u \
    -m NaVILA_CaMRA.integration.manual_isaac \
    integration/configs/manual_isaac_corridor_v1.json "$run_dir/corridor" --device cpu \
    >"$run_dir/corridor.log" 2>&1
```

配置指定冻结地图 ID 与哈希、地图坐标起点、截止时间和动作顺序。初始朝向取自地图登记，动作使用接收时的实测位姿。动作列表以唯一的停车动作结尾。位置目标先检查边界、障碍、安全缓冲区和静态网格连通性，转向沿用冻结足迹的扫掠检查。

冻结场景加载器先初始化 Isaac 环境。记录回合开始时执行一次任务复位并做 200 个物理步的零指令热身。之后的导航、Go2 控制及物理分别以 10、50 和 200 Hz 运行，目标切换沿用同一任务时钟和预算账本。此入口以停车确认结束动作序列。整趟导航任务的终点由后续场景登记。

- `REQUEST.json` 记录运行来源。启动前拒绝写入 `REJECTED.json`。
- `manual/full/result.json` 给出该序列的结果，`goals.json` 记录目标及拒绝原因，`feedback.json` 保存动作回执。
- `reset.json`、`navigation.json`、`commands.json`、`substeps.json` 和 `energy.npz` 可复核物理步、指令和正关节机械功。
- Isaac 退出时可能返回 0，包括已记录拒绝的回合。检查 `ERROR.json`、`FINISHED.json` 和结果中的 `status`，其中 `completed` 表示手工动作序列完成。
