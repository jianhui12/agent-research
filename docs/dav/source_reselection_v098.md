# v0.9.8 ｜ 恢复后验证和恢复源重选

[小图对照](source_oracle_v098.md) 将复查对象与恢复源分开限制。近似只改变恢复提交后的候选恢复源集合，沿用 v0.9.7 的根动作门槛和只检查新输出的范围。这里的“全源”限定在该局部子树，精确 V1R2 还会搜索其他首次恢复动作、验证后的两次恢复和回滚分支。

## 条件决策

首次恢复提交后得到可观察状态 s。给定可行源集合 A，定义

    B(A,s) = min(停止损失, min_{r∈A} 恢复 r 的期望总成本)
    H(A,s) = min(B(A,s), min_u [验证费(u) + Σ_y P(y|s,u) B(A,s_{u,y})])

观测后才极小化，允许通过和失败时选择不同逻辑源或停止。无观测重做收益为 S − B，复查收益为 B − H，S 是提交后立即停止的损失。将两项之和乘提交概率，扣除首次恢复成本估值中的对应部分，比较现在验证与先恢复。扩大 A 保证 H 不增，单独的复查收益未必增加。根估值仍是近似，不能由此证明实际执行的成本下降。

- risk_joint_zero 是主对照，recheck_joint 是 v0.9.7 的同源对照。
- reselect_pair 将原逻辑源和根节点直接恢复 Q 最小的另一个可行源映射到提交后的当前版本。仅用根排序筛选，不沿用旧版本的预期成本。原源不可行时至多保留一个替代源。
- reselect_all 枚举提交后全部可行恢复源。两源和全源均独立地给每个观测分支估值，仅复用同一验证子树的操作路径。没有可行源时收益为零。没有新输出可查时仍允许直接重做。回滚不增加延续价值。
- 每个候选源只枚举一次操作树。若新输出数为 U，每个源最多需要 1+2U 次条件成本计算，候选数从全部可行版本缩至至多 2。该界不包括原有的根规划。实际执行仅走首步，再从真实可见状态重规划。轨迹的 sources、blind_source、by_label 是估值证据，不代表已执行。

## 验证与验收

先运行 pytest 及种子 1064 的两拓扑各两例冒烟。用 scripts/score_sources.py 读取已保存的小图结果，按相同首动表计算首步遗憾。两源保留比例为共同触发点上 Σ(H同源 − H两源) / Σ(H同源 − H全源)，每项均乘提交概率。目标至少 80%，分母为零不判定。报告回放次数、耗时与是否改变首步。观察到小图参考结果后选择了近似，该比较属于机制诊断。

开发种子 61。主比较两源减 Z，全量平均 J 的环境种子簇配对 95% 百分位区间（10000 次，20261224）上界小于 0，失败任务和有害提交均不增加，p95 不高于 Z 的 110%，配对齐全无执行错误才晋级。其余配对为诊断。留出数据只在最终候选确认后使用。

```bash
export PYTHONPATH=src
python scripts/score_sources.py results/source_v098_grid.jsonl results/source_v098_scores.jsonl
python -m dav.benchmark --profiles derived --topologies fanout random_dag --policies risk_joint_zero recheck_joint reselect_pair reselect_all --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional --episodes 120 --seed 61 --workers 40 --trace --output results/source_v098_dev61.csv
```
