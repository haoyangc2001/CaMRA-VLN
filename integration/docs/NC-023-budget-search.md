# NC-023 局部预算搜索与回退

开发验证入口 `budget_validation --search` 沿用 NC-022 的走廊、首个 25 cm 位置目标、冻结模型和 Go2 v2。启动任务前保存所用方法、额度、原因、五档查询和二分轨迹。实验允许使用场景地图事前登记的固定总预算回退。 [场景配置](../configs/manual_isaac_nc012_v1.json) · [五档对照](NC-022-budget-validation.md)

## 选择规则

- 复用冻结的五档查询与保留一档余量规则。只有五档支持一个由不可行转为可行的边界，且首个可行档之后还有一档，才在相邻两档之间尝试二分。复用原工具探测区间内部，确认采样点的可行性方向一致。最终报告宽度至多 0.5 J 的区间，拟采用已查询为可行的上端点。
- 最低档已判为可行时，沿用五档规则给出的留量额度。二分未达到区间精度时也可沿用这项五档选择。
- 五档全不可行、非单调、非有限、恰为零或最高档才首次可行时，使用事前登记的固定预算。未登记固定预算时拒绝。区间内发现非单调或无有效预测时也走相同回退。 [接入实现](../budget_search.py) · [冻结五档](../../CaMRA/navigation/src/camra_navigation/budget/guarded.py) · [冻结二分](../../CaMRA/navigation/src/camra_navigation/budget/search.py)

## 验证结果

17 个新增独立用例覆盖已知单调阈值、区间内和五档的非单调、全不可行、非有限值、精确零值、最低档已可行、最高档余量不足。单调用例在 92.3 J 的人工阈值上返回约 92.08–92.50 J 的区间，选取实际查询过的 92.50 J。加上集成回归和原预算测试，共 150 项通过。 [独立用例](../tests/test_local_budget_search.py)

走廊实跑五档额度为 13.098–24.324 J，网络均判为首段不可行，输出方法 `fixed`、额度 341.710 J、原因 `no_feasible_grid_budget`。Isaac 按该额度完成前进、转向、前进和停车，第 1106 个物理步确认停稳。首段 10.142 J，全程 41.667 J，余额 300.043 J。逐步机械功复算与在线账本一致，全程无缓冲区进入、碰撞、跌倒或越界记录。 [实际决策](/pub/data/caohy/work/navila_camra_integration/NC-023.VGuJlE/isaac-1/budget-search/full/budget_decision.json) · [复算结果](/pub/data/caohy/work/navila_camra_integration/NC-023.VGuJlE/audit.json)

二分端点只反映所测区间内网络的预测边界，单调性也只检查了取样点。该走廊没有满足条件的预测边界，Isaac 证据覆盖固定额度回退。整趟的最低可行额度和节能幅度仍需要正式配对试验。

## 复现

tiger12.ios.ac.cn 上使用 Python 3.11.18。Isaac 在 tmux `%4` 从仓库 `NaVILA_CaMRA` 运行。回归和复算在 `%7` 从仓库根目录运行。首次回归收集因同名测试文件中断，改名后通过。

```bash
bash /pub/data/caohy/work/navila_camra_integration/NC-023.VGuJlE/run.sh isaac-reproduction
bash /pub/data/caohy/work/navila_camra_integration/NC-023.VGuJlE/test.sh
```

物理原始数据位于 `isaac-1/budget-search/full`。 [运行根目录](/pub/data/caohy/work/navila_camra_integration/NC-023.VGuJlE) · [回归日志](/pub/data/caohy/work/navila_camra_integration/NC-023.VGuJlE/pytest-2.log) · [复算脚本](/pub/data/caohy/work/navila_camra_integration/NC-023.VGuJlE/audit.py)
