# v0.9.5 输出验证优先的单因素试验

V1R1 比较一次验证和一次恢复的条件计划。实际执行后反复重规划，局部估值没有计入下一步剩余验证预算的用途。上游节点可能同时影响多个输出，但检查上游后仍可能漏掉输出自身的独立错误。反过来，只查输出可能丢失指导共享恢复的信息。这里检验前一种代价是否占主导。

若 risk_joint_zero 首步验证非输出，只在当前输出版本中选择 Q 严格低于最佳直接恢复和停止的最低 Q 验证。无合格输出时保留原动作。新策略 target_priority 不改变动作类型、恢复估值和真实目标。minimum_cost_plan 和 frontier 保留原始规划结果，selected_plan 记录实际计划。策略不读取真值。

开发 seed 61，两种拓扑各 120 例，derived 事务恢复，验证与恢复预算 5 和 10。对所有任务计算候选减对照的平均 J 差，按环境种子成簇配对重采样 10000 次。95% 区间上界小于 0、失败和有害提交不增加、执行无误、p95 不超过对照 110% 才晋级。补充记录未验证全部逻辑输出的任务数。冒烟另用 seed 1061，每拓扑两例。留出集仅最终候选一次使用。

```bash
PYTHONPATH=src python -m dav.benchmark --profiles derived --topologies fanout random_dag --policies risk_joint_zero target_priority --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional --seed 61 --episodes 120 --workers 40 --trace --output results/target_v095_dev61.csv
```
