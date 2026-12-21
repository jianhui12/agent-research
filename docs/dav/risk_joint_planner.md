# DAV v0.9.2 事务恢复风险与闭环决策

本轮在 v0.9.1 的联合损失分布上加入决策规则，比较同一环境下风险控制对原始 J、成功率和实际退化的影响。保留原有 joint_v1r1 作为基线。新策略需显式选择，且仅支持 transactional。

## 规划范围

每次决策枚举立即停止、直接恢复、先验证再按观测选择恢复或停止。每条确定性计划最多验证一次、恢复一次。只执行首个动作，随后基于新证据和剩余预算重规划。trace 中的 continuation 是估值时的后续方案，实际下一步可能变化。

- Q 为当前计划的预期目标损失与新增加权开销之和，历史开销不参与动作排序。S 为立即停止的 Q，Q* 为所有候选计划中的最小 Q。
- D 为计划内恢复使目标损失增加的正部期望，即 E[max(Y − X, 0)]。X、Y 分别为该次恢复前后的目标损失。操作回滚时 D 的贡献为零，已发生的恢复开销照计。停止时 D 为零。
- 验证动作对所有正概率观测分别计算后验，再按观测概率汇总后续 Q 和 D。验证成本只加一次。在每个观测分支去掉被支配的选择，组合剩余分支后在根节点统一施加约束。若所有观测都导致同一动作，直接执行该动作即可。
- 仅在一次决策内复用恢复操作路径和概率。该优化依赖合成模型中操作成功与语义真值独立、验证不改变图和恢复预算的假设。每个分支重新计算新旧损失联合分布。比较时将 Q、D 和惩罚分数取到小数点后 12 位来处理浮点并列，记录保留原精度。相对停止的收益需超过 1e-12 × max(1, |S|)。
- 默认计算上限为 18 个因子变量、每个恢复候选 4096 次回放、每次决策 50000 个搜索计数和 100000 次总回放。超限报错，由 benchmark 隔离失败配对组。不同规划器的搜索计数含义不同，请另报耗时。

| 策略 | 规则 |
| --- | --- |
| risk_joint_eta01、risk_joint_eta025、risk_joint_eta05、risk_joint_eta10 | 最小化 Q + ηD。η 依次为 0.1、0.25、0.5、1.0 |
| risk_joint_eps025、risk_joint_eps05 | 在 Q ≤ min(S, Q* + ε) 下最小化 D。ε 分别为 0.25、0.5。收益很小时可以停止 |
| risk_joint_adaptive | 在 Q ≤ Q* + ρ(S − Q*) 下最小化 D。探索性设定 ρ = 0.1 |

自适应约束只保留当前规划相对停止的至少约 90% 预期收益。它不保证整轮实际 J 的改善，也不约束任一给定观测分支的损失。所有策略均以原始 J 评价，风险惩罚只参与选动作。

## 运行与复现

在项目根目录激活虚拟环境后执行。脚本参数依次为种子、每个拓扑的 Episode 数、并行进程数。下例包含 fanout 与 random_dag，各 50 组，每组运行 8 种策略。使用 derived、验证预算 5、恢复预算 10。日志追加，遇到同名 SQLite 检查点时自动传入 --resume，沿用已有配置与源码一致性校验。请勿同时启动两个同名任务。

```bash
mkdir -p results/logs
name=risk_joint_v092_50_seed56
nohup bash scripts/run_risk_joint.sh 56 50 16 \
    >> "results/logs/$name.log" 2>&1 < /dev/null &
echo $! > "results/logs/$name.pid"
tail -f "results/logs/$name.log"
```

开发冒烟测试使用参数 55 5 6。新种子 56 用于筛选，选定策略后应另留独立种子评估。旧版本检查点不能用于新策略。若改动源码请使用新输出路径或新种子。

## 核对结果

输出前缀为 results/risk_joint_v092_50_seed56。先核对 manifest、错误记录和完整配对数。分析时用种子、场景、拓扑、Episode 对齐策略，分别报告两个拓扑的配对差值。

- CSV 的 total_cost 保留原始 J。harmful_commits 与 beneficial_commits 分别计数目标总损失上升和下降的事务提交。realized_degradation 和 realized_improvement 分别累加各步损失差的正部及负部绝对值。它们可同时为正。risk_stops 记录原始成本有正收益而风险规则选择停止的次数。
- summary.csv 中上述计数和损失按 Episode 取均值。harmful_commit_rate 为有害提交总数除以提交总数，零提交时留空。worst_5pct_mean_cost 为 J 最高的 ceil(n/20) 个 Episode 的均值。小样本时该指标易受个别轨迹影响。
- trace.jsonl 的 decision 含 minimum_cost_plan、selected_plan、frontier、cost_limit 和风险参数。版本真值只用于执行与离线统计。recovery.commit_loss_delta 是提交前后的实际目标损失差，未提交时为 null。多次恢复可抵消前一次的损失，需同时看最终 J 和过程中发生的退化。
