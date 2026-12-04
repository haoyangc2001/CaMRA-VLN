# NC-002 集成运行环境和资源

2026-11-25 在 `tiger12.ios.ac.cn` 核对 Paper `98be022`。环境及模型元数据探测使用 tmux `%4`，检查源自 `/pub/data/caohy/repositories/Paper`。固定回合验证使用 tmux `%2`，工作目录为 `/pub/data/caohy/repositories/Paper/NaVILA_CaMRA`。

| 资源 | 位置与版本 |
| --- | --- |
| Isaac 解释器 | `/pub/data/caohy/run/camra-tiger12-navigation/venv/bin/python`，Python 3.11.18 |
| Isaac 及推理依赖 | Isaac Lab 0.47.2，Isaac Sim 5.1.0.0，torch 2.7.0，torchvision 0.22.0，NumPy 1.26.0，Transformers 5.22.1 |
| Go2 v2 控制包 | `/pub/data/caohy/camra_bundles/frozen/camra_go2_velocity_it2999_v2`，树散列 `d0f0ec3cf0dc56bf7943ff0f7853483123eb82497476b9a5786d5f17a1954d1f` |
| Go2 仿真资产 | `/pub/data/caohy/unitree_model/Go2`，外部 Go2 目录存在。冻结控制包中的资产随包校验 |
| 完整导航候选 | `/pub/data/caohy/work/camra_navigation/nav064_terminal_tail_v1_full_s0/state.pt`，SHA-256 `f668111574ac03bb1f39e3e5cef79af645daf30c1fab6ffeda39c5832f204dfa` |
| 无校准导航候选 | `/pub/data/caohy/work/camra_navigation/nav065_guarded_refit_v4/nav064_terminal_tail_v1_uncalibrated_s2.pt`，SHA-256 `da13e365ac06f7638657d89e95cece3df93ebc010888df60d4a87e1e9891e24b` |
| 原回合 | `/pub/data/caohy/work/camra_navigation/nav045_tiger12_clean_v1/l1_empty-s5001/method_selected_budget/full` |
| 保存的复跑 | `CaMRA/navigation/delivery/nav051_reproduction_v1/attempt-001`，相对于系统根目录 |

按复现说明，将导航和校准源码加入 `PYTHONPATH`，设置 `CUDA_VISIBLE_DEVICES=` 后使用注册解释器执行以下三项。

| 核验 | 结果 |
| --- | --- |
| `reproduce_navigation.py check` | 退出 0。两种导航候选的 actor 和两个 critic 均可在 CPU 加载，原回合可复算。 |
| `reproduce_navigation.py audit --attempt <保存回合绝对路径>` | 退出 0。原回合与保存复跑均无碰撞到达。复跑比原回合少 0.020 秒和 0.465466 J，登记的精确比较字段一致。 |
| `verify_frozen_bundle.py --bundle <冻结控制包>` | 退出 0。29 个文件的散列与只读检查通过。TorchScript 和 ONNX 在 CPU 上对照 512 条保存的样本通过，最大绝对误差分别约为 1.91e-6 和 9.54e-7。 |

核验新日志位于 `/pub/data/caohy/work/navila_camra_nc002.iSBFi9/`，包含 `check.log`、`audit.log` 和 `go2-v2.log`。新集成运行与日志登记到独立根 `/pub/data/caohy/work/navila_camra_integration/`，每次运行使用独立子目录。已确认父目录可写且目标路径未被占用，首次运行时再创建。 [锁定清单](../../CaMRA/navigation/delivery/navigation_bundle_manifest_v1.json) · [固定回合核验说明](../../CaMRA/navigation/docs/reproduction.md)

## NaVILA 资源探测

- 官方项目给出的导航权重是 `a8cheng/navila-llama3-8b-8f`。公开模型元数据可访问，查询到修订 `b2294e96581454468d6b94f38201f4f965ef48b7`，无访问门槛。快照约 17.00 GB，其中权重约 16.99 GB（约 15.8 GiB）。这只给出权重体量，GPU 上还要为图像编码、KV 缓存和运行时留空间。实际下载、加载与峰值测量留给 NC-015。 [官方权重](https://huggingface.co/a8cheng/navila-llama3-8b-8f)
- 上游示例使用 Python 3.10、torch 2.3.0、torchvision 0.18.0、Transformers 4.37.2 和匹配的 FlashAttention 轮子。与现有 Isaac 依赖不同，NC-015 在独立语义进程及环境验证。 [依赖声明](../../NaVILA/pyproject.toml) · [上游安装脚本](../../NaVILA/environment_setup.sh)
- tiger12 探测到四张 L40，各 46068 MiB，两张 RTX PRO 6000 Blackwell Max-Q，各 97887 MiB。驱动 580.178.04，`/pub` 可用约 14 TiB。这是容量盘点，正式运行的设备和资源使用由对应任务登记。
