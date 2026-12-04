# NC-020 图文闭环小批验证

三类场景各一回合，使用任务 19 已运行的开发走廊。沿用官方 NaVILA 权重、冻结 CaMRA、Go2 v2 和场景终点判定。每回合的仿真时限为 20 秒，初始固定预算为 341.7097 J。终点按实测位置误差 ≤ 0.05 米、航向误差 ≤ 5° 和停稳条件复核。安全事件、预算和局部目标执行逐步记录。 [运行入口](NC-019-semantic-isaac.md) · [判定与计量](NC-004-task-accounting-v1.md)

| 场景 | 记录的行为 | 回合结果 | 正关节机械功 |
| --- | --- | --- | ---: |
| 地标起初可见 | 模型两次让 Go2 左转。失去地标后，18 个前进目标均被安全检查拒绝，随后发零速等待 | 超时，离终点 1.611 米 | 27.185 J |
| 转向后才看见地标 | 起步图中无红标，1.5 秒时首次拍到。两次转向后执行了三段前进，最后一段在距局部目标 0.229 米时触发停滞判定 | 离终点 1.027 米，发出停令后 0.665 秒确认停稳 | 60.075 J |
| 途中通道被挡 | 第 200 步插入挡板并用 PhysX 读回。同一导航边界检查并保留原地转向。第 420 步首个前进目标落在挡板缓冲内，随后另有可接纳的小目标，最终因前进停滞进入停车 | 离终点 5.195 米，发出停令后 0.810 秒确认停稳 | 91.399 J |

三回合均无碰撞、跌倒、越界、缓冲区进入或超支。场景完成 0/3，模型没有给出合约内的停车指令。小批验收覆盖了转向、前进、换目标、拦截、等待与实测停稳。脚本核对了 42 条回复的请求号和帧历史、8520 个物理步的连续记账、终点误差及挡板几何同步。 [逐回合复核](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/verification.log)

挡板宽 0.20 米、跨走廊 7.60 米。第 420 步的候选点距挡板边缘约 3.066 米，小于冻结的 3.119 米安全半径。它到侧墙的距离约 3.326 米。这个候选因挡板被拒绝。其他候选也可能受侧墙约束。 [挡板读回](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/blocked-final/semantic/full/barrier.json) · [目标记录](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/blocked-final/semantic/full/goals.json)

## 复现与原始记录

沿用任务 19 的命令，分别传入 `integration/configs/semantic_isaac_nc020_visible_v1.json`、`semantic_isaac_nc020_turn_v1.json`、`semantic_isaac_nc020_blocked_v1.json`，输出目录各自新建。转向场沿用 3 秒实际回复期限，另外两场重跑使用 `--reply-timeout-s 8`。该选项同时放宽回复期限和帧的墙钟年龄限制，仿真帧龄仍为 2 秒。原始结果用于链路诊断，三场的实际推理延迟分别报告。

可见场和挡路场首轮因控制边界晚于 3 秒期限触发停车，移到另一张卡渲染的尝试因相机初始化失败结束。最终用原渲染卡并把模型放到另一张 L40，保留全部尝试。运行目录中的 `run.sh` 包含所用环境和固定配置散列。 [运行脚本](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/run.sh) · [首轮过期记录](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/visible/semantic/full/result.json) · [相机错误](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/visible-retry/ERROR.json)

[可见场结果](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/visible-final/semantic/full/result.json) · [转向场结果](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/turn/semantic/full/result.json) · [挡路场结果](/pub/data/caohy/work/navila_camra_integration/NC-020.SaoHPV/blocked-final/semantic/full/result.json)
