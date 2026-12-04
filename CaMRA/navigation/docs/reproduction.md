# Go2 导航闭环复现

任务 51 复跑任务 45 已登记的无扰动回合 `l1_empty-s5001`。完整方法用两个价值网络选起步预算，策略网络每 0.1 秒发一次速度指令。Go2 v2 在 Isaac 中执行，预算余额逐物理步扣实际正关节机械功。以无碰撞到达判断成功，实际能耗和超支单独记录。

## 在 tiger12 核验已保存结果

在 `tiger12.ios.ac.cn` 的 tmux 服务 `camra-tiger12`、会话 `nav-device-setup` 中执行。清单固定解释器、资产、权重、训练及导航契约、预算规则、评估配置和原回合身份。

```bash
cd /pub/data/caohy/repositories/Paper/NaVILA_CaMRA
export PYTHONPATH="$PWD/CaMRA/navigation/src:$PWD/CaMRA/calibration/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
navpy=/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python
runner=CaMRA/navigation/scripts/reproduce_navigation.py
"$navpy" -B -u "$runner" check
"$navpy" -B -u "$runner" audit \
  --attempt "$PWD/CaMRA/navigation/delivery/nav051_reproduction_v1/attempt-001"
```

`check` 核对冻结来源并在 CPU 重载策略网络和两个价值网络，同时离线复算原回合。`audit` 复算已交付的回合。任务 53 在上述环境重新运行这两条命令，均退出 0。`run` 是任务 51 已执行的首次运行入口，现有尝试登记后会拒绝再次创建。

## 查看结果与恢复

新轨迹位于 `CaMRA/navigation/delivery/nav051_reproduction_v1/attempt-001/`。在 `stdout.log` 查看仿真日志，在 `REVIEW.json` 查看原回合和复跑的无碰撞到达、用时和能耗。原始关节力矩、速度及逐步扣账保存在该次运行的回合目录。

Git 跟踪各尝试目录的 `REVIEW.json`。Isaac 缓存、运行状态和原始轨迹由 Git 忽略，留在工作区供离线复算。

按用户确认的交付口径，固定回合复跑须无碰撞到达，用时和实耗须接近原回合，并报告两者差值。步数用于记录轨迹，预算差额单列。同一条轨迹的在线实耗与离线复算仍沿用任务 45 的 1e-9 J 绝对容差。

目录迁移后从 `Paper/NaVILA_CaMRA` 启动。旧冻结清单中的仓库绝对路径按相同相对路径映射到这个目录，逐文件比对原散列。仓库外的注册解释器、权重、资产和旧轨迹仍用原登记位置。历史任务的原始工作目录和命令可在 Git 提交 `13686cf` 中查阅。

## 2026-11-23 首次复跑

原回合和复跑均无碰撞到达，起步预算 528.839334 J 和五次价值查询一致。复跑用时 43.095 秒，实耗 468.717985 J，分别比原回合少 0.020 秒（约 0.05%）和 0.465466 J（约 0.10%）。该条轨迹的在线与离线实耗相差约 1.5e-12 J，符合原复算容差。本回合按确认的交付口径通过。 [保存结果](../delivery/nav051_reproduction_v1/attempt-001/REVIEW.json)

开跑前曾要求物理步数一致，用时差不超过 1e-8 秒，实耗差不超过 1e-9 J。复跑少四个物理步，时间和实耗均超出当时的跨次容差，该结果保留在工作记录中。原回合在同一应用中排第四，复跑在新应用中排第一，预热后的起点位置相差约 2.86 微米。

遇到中断先查原 tmux、退出标记和尝试目录。现有结果位于已完成的 `attempt-001`，复核使用上面的离线命令。
