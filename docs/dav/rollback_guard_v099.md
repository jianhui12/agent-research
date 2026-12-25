# v0.9.9 回滚保护与开发集消融

## 单独控制大范围回滚

延续 [动态两源](dynamic_sources_v099.md) 与 [父节点对照](parent_sources_v099.md)。当 Z 已打算用掉最后一次可负担验证、候选改为提前恢复时，判断这笔事务是否涉及至少两个当前下游版本。排除历史旧版本，源本身不计入两个下游。

事务只有一条全部成功的提交路径。设 a 为提交概率，C 为首笔事务实际花费，C_ok 为按成功子图预算差得到的提交花费。复用同一枚举计算

    W = E[C × 1(回滚)] = E[C] − a C_ok

没有提交路径时第二项为零。W 是无条件的预期浪费。若涉及至少两个下游且 W 严格高于一次源操作费，保留 Z 的原验证。Q 已包含全部路径花费，不再扣除 W。风险规则不影响基线本来就要执行的直接恢复，不保证实际所有回滚都减少。提案、否决、估计 W 和实际回滚分别记录。

## 一次配对验证

| 筛选 | 不设门槛 | 回滚保护 |
|---|---|---|
| 固定两源 | reselect_pair | guarded_pair |
| 新输出动态筛选 | dynamic_pair | guarded_dynamic |
| 允许父节点替代（探索） | parent_pair | guarded_parent |

同任务附加 risk_joint_zero 和 reselect_all。验证与恢复预算 5 和 10，derived 事务语义，两个拓扑各 120 个开发任务，seed 61，冒烟 seed 1066 各 2。唯一主比较是 guarded_dynamic 减 Z 的全量平均总成本 J。按环境种子跨拓扑整簇配对重采样 10000 次（随机数种子 20261224）。95% 百分位区间上界小于零，失败任务和有害提交不增，p95 不超过 Z 的 110%，完整且无执行错误才晋级。其他比较只作诊断。预留种子只供最终候选。

全源收益保留率为 (J_Z − J_候选)/(J_Z − J_全源)，仅在全源均值低于 Z 时描述，分母小时不稳定。另报全量回滚支出、大范围子集和配对差，不根据未发生的假想路径计算实际节约。比较回放次数及 p95，注意两棵树只限定提交后续策候选数。

```bash
export PYTHONPATH=src
python -m pytest -q
python -m dav.benchmark --profiles derived --topologies fanout random_dag --policies risk_joint_zero reselect_pair reselect_all dynamic_pair guarded_pair guarded_dynamic parent_pair guarded_parent --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional --episodes 120 --seed 61 --workers 40 --trace --output results/guard_v099_dev61.csv
```
