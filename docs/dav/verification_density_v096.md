# v0.9.6 按单位验证预算的净收益排序

V1R1 计入当步费用，却没有估计余下预算在多次重规划中的价值。输出优先可能增加高价检查。本轮单独检验价格归一化能否增加有效检查并降低总成本。两个策略都直接从原始零风险规划器派生，本轮没有启用输出优先。

令 B 为停止和所有立即恢复方案的最小 Q。仅当 risk_joint_zero 选验证时，在 Q 严格小于 B 的验证计划中最大化 (B − Q) / 验证价格，平局按原 Q 排序。Q 已含验证费，不作二次扣费。有正收益的免费验证优先。排序未计入检查间的冗余和互补关系，属于启发式。原始 Q、D 前沿和真实计分保持不变。

主指标和门槛沿用 [v0.9.5](target_priority_v095.md)。开发种子 61，冒烟 1062。按环境种子整簇重采样 10000 次，固定种子 20261224。记录漏查、验证及复查次数。执行命令需使用新的输出路径。

```bash
PYTHONPATH=src python -m dav.benchmark --profiles derived --topologies fanout random_dag --policies risk_joint_zero verification_density --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional --seed 61 --episodes 120 --workers 40 --trace --output results/density_v096_dev61.csv
```
