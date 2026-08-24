# Na_MCRA 底层控制迁移交付报告

## 结论

Na_MCRA 已完成从原始单价值 PPO 到 Phase 1 MCRA-PPO 的 IsaacLab/PyTorch
迁移，并通过单元测试、IsaacLab smoke、play/JIT 和固定预算推理验证。上层
VLA 接口、Go2、LiDAR 高度图、12 维关节目标位置、延迟 PD 和 50 Hz 控制契约
保持不变。完整训练没有在本次开发中执行，后续由用户使用默认随机化任务训练。

## 已交付的算法与工程

- `leggedloco/mdp/mcra.py`：预算 `z`、非负控制成本、危险集合、持久
  `avoid`、连续速度跟踪 Reach 窗口和 reset 语义。
- `leggedloco/envs.py`：在原 ManagerBasedRLEnv/奖励/PD 链路外维护 MCRA 状态，
  区分 danger、Reach 和 timeout 数据。
- `mcra_actor_critic.py`：12 维 Actor、Cost Value 和 Reachability Value。
- `mcra_targets.py`、`mcra_ppo.py`：联合价值
  `max(V_reach, V_cost-z)`、显式终止语义、Reachability backup/GAE 和三优化器
  PPO 更新。
- RolloutStorage、OnPolicyRunner 及 history runner：保存 MCRA 字段、目标和日志，
  同时保留标准 PPO baseline。
- `budget_search.py`：Phase 2 批量保守二分搜索；`fixed` 是默认实时模式，
  `search` 为低频/离线模式。
- Go2 任务注册：`go2_vision_mcra`、`go2_vision_mcra_deterministic` 及 play 变体。
- `eval_low_level.py`、测试和文档：统一评测、JIT 导出检查、随机化/确定性归因。

## 短程评测

以下 checkpoint 均为 smoke training 产物，不能代表完整训练性能。随机化
baseline/MCRA 使用 2 环境、seed=42、24 控制步；确定性对照使用 2 环境、48
控制步。`cost` 是每控制步平均归一化成本，括号内为对应步数的累计估计。

| 策略/环境 | 速度误差 | yaw 误差 | 动作变化 | done/危险率 | Reach | cost（累计） | 吞吐 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline PPO / 随机化 | 0.5017 | 0.8946 | 0.0146 | 0 | N/A | N/A | 5.47 env-steps/s |
| MCRA-PPO / 随机化 | 0.7196 | 1.1268 | 0.1320 | 0.0417 | 0 | 0.01117 (约 0.268) | 4.52 env-steps/s |
| MCRA smoke / 确定性 | 1.0381 | 0.9626 | 0.00918 | 0 | 0 | 0.00785 (约 0.377) | 59.16 env-steps/s |
| 随机化训练 checkpoint / 确定性（交叉） | 0.9965 | 0.7487 | 0.0233 | 0 | 0 | 0.00747 (约 0.359) | 61.02 env-steps/s |

交叉结果表明，随机化会放大动作抖动、控制成本和提前终止；确定性对照用于
归因，不替换默认随机化训练。所有短程结果 Reach=0，说明 smoke 训练不足以
形成稳定速度跟踪策略。

## Phase 2 与实时性

Toy 二分测试在 8 次迭代内恢复 `z*=0.35`，并能显式报告上界不可行。4096 个
701 维 critic 观测的 CPU 搜索耗时 15.28 ms。真实 IsaacLab search smoke
每 10 个低层步搜索一次，平均搜索耗时 27.74 ms；smoke checkpoint 的可行
bracket 比例为 0，按设计回退到上界。因此 `fixed` Phase 1 保持实时默认，
Phase 2 只作为低频/离线辅助，待完整训练和异步部署集成后再评估在线启用。

## 部署前验证

`play.py` 成功加载 deterministic MCRA checkpoint 并连续运行；导出并独立加载
`exported/policy.jit`，输入 `[2,506]` 输出 `[2,12]` 且有限。固定预算推理
记录：配置控制频率 50 Hz，策略推理均值 0.284 ms，动作范围
`[-0.9854, 0.7872]`，48 步无终止。控制契约仍为 `dt=0.005`、decimation=4、
DelayedPD 4 步延迟、stiffness 40、damping 1、effort limit 40、action scale
0.25。

## 验证与运行入口

```bash
conda activate na_mcra
cd /home/caohy/repositories/VLA_MCRA/Na_MCRA
python -m unittest discover -s tests -p 'test_*.py'

# 默认随机化 Phase 1 训练（完整训练由用户执行）
/home/caohy/IsaacLab/isaaclab.sh -p scripts/train.py \
  --task=go2_vision_mcra --num_envs=4096 --headless

# 确定性诊断 smoke
/home/caohy/IsaacLab/isaaclab.sh -p scripts/train.py \
  --task=go2_vision_mcra_deterministic --num_envs=2 --max_iterations=1 --headless

# 固定预算评测
/home/caohy/IsaacLab/isaaclab.sh -p scripts/eval_low_level.py \
  --task=go2_vision_mcra --load_run=<run> --checkpoint=model_0.pt \
  --num_envs=2 --steps=48 --headless

# Phase 2 低频搜索评测
/home/caohy/IsaacLab/isaaclab.sh -p scripts/eval_low_level.py \
  --task=go2_vision_mcra --load_run=<run> --checkpoint=model_0.pt \
  --budget_mode=search --budget_search_period=10 --headless
```

## 已知限制

1. 当前 checkpoint 只用于 smoke 验证；不能据此宣称 MCRA 已优于 baseline，
   必须完成用户计划的长时间随机化训练和多 seed 评测。
2. MCRA 理论中的确定性动力学假设与默认随机化环境并不完全一致；本次保留
   随机化作为默认，并提供 deterministic 对照，而不是修改理论或环境契约。
3. Phase 2 搜索尚未形成异步实时部署链路；同步搜索超过一个 50 Hz 周期，故
   默认关闭。
4. 尚未进行真实 Go2 远程操作或硬件闭环验证；部署前仍需实机安全审查、限幅和
   逐级测试。
