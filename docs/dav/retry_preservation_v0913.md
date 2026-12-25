# DAV v0.9.13　验证失败后的同源重试与局部替代

## 研究问题

恢复事务提交只表明各操作执行完成。提交前错误的目标可能变对，原本正确的目标也可能被重算为错误。若随后某个新版验证失败，重新执行整片恢复既可能纠错，也可能覆盖刚刚修对的结果。检验把这一风险显式用于动作排序，能否减少无必要的大范围重算，同时改善完整任务成本。

### 何时触发

在 DAVState.record_recovery 里只为已提交事务记录新源版本及整批旧版到新版的替换。派生节点作为源时也执行 recompute，仅看操作名无法判别来源。回滚保留已观察的操作成败和实际花费，丢弃的临时版本不加入历史。

当 v0.9.12 拟执行单笔恢复、无可支付的验证、候选版本确为先前事务产生的新源，且同批仍然可用的当前下游至少一个验证失败时，重新排序。新版本上的验证必然晚于其产生。旧版的失败证据不能触发新版重试。保留验证、双末端计划和其他动作的现有排序及执行流程。

### 候选与边际收益

在同一状态比较同源重试、局部恢复和停止。局部源必须处于当前下游、能提交、覆盖本批至少一个失败对象，且含源的作用集合为完整恢复的真子集。局部期望支出和无条件期望回滚支出均不得超过整片恢复。先前支出属于沉没成本。令 L 为当前停止损失，p 为候选提交概率，S 为该事务实际花费，L′ 为提交后的条件期望损失。

    Q = L + λ_r E[S] + p (L′ − L)
    G = L − Q

G 为单笔净收益。重试相对局部替代的额外净收益为 G_重试 − G_局部。两者使用相同的观测和操作历史。仍然只执行选中的首笔，后续正常重规划。局部替代不保证整条轨迹的重算总量下降。

### 三版本联合估值

对会被改写、此前由已提交恢复产生的当前目标 i，用 X⁻、X、X⁺ 表示其直接前驱、当前、假定这次提交后版本的错误指示量。在成功图上保留历史版本，给定所有已见验证证据推断三者的联合后验。不能相乘三个边际概率，尤其当重放共享上游时。w 是目标错误损失。

    H = p Σᵢ wᵢ P(Xᵢ=0, Xᵢ⁺=1 | 证据, 提交)
    R = p Σᵢ wᵢ P(Xᵢ⁻=1, Xᵢ=0, Xᵢ⁺=1 | 证据, 提交)

0 ≤ R ≤ H。H 包括原本就正确且上次保持正确的目标，R 只保护上次由错变对的目标。不同目标的损坏不会被另一个目标的改善抵消。回滚没有语义覆盖损失，p 只乘一次。祖先和后代版本的错误相关性由精确后验处理。

### 消融与证据边界

| 策略 | 排序规则 |
|---|---|
| risk_joint_zero | 正式基线 Z |
| order_safe | v0.9.12 |
| retry_stop | 满足门槛即停止 |
| retry_local | 仅在局部与停止之间选最低 Q |
| retry_total | Q 加本次所有目标总损失增量的正部期望 |
| retry_damage | Q + H |
| retry_preserve | Q + R，唯一主候选 |

Q 中已有全部语义损失的期望。额外的风险权重 1 表示在排序时愿意让渡至多等量的净收益来保护成果，属于风险偏好。score 只用于本次选择，expected_total 和评测 J 只报未加偏好项的原始成本。风险组平局保留原动作。拒绝全部恢复时须核对 trace 的 stop_decision，不能只读 steps。retry.options 记录每个动作、成本、净收益、三类风险、期望开销和各目标概率。

开发种子 61 每拓扑 120，另以开发种子 62 每拓扑 240 复验，不混合两批。主比较 retry_preserve 减 Z，Fanout、Random DAG 按环境种子整簇配对重采样 10000 次，随机种子 20261224。全任务 J 的双侧 95% 百分位区间上界小于零，失败数、有害提交数和大范围回滚费用均不超过 Z，p95 不超过 Z 的 110%，配对完整、零执行错误，且相对 order_safe 大范围重复下游费用下降，两批均通过才能进入新留出确认。大范围至少两个当前下游。仅对先前已提交生成版本上实际执行的下游重算计费。留出种子 81 在 v0.9.12 已封存。

### 复核与运行

48 个小图状态各有三目标。前后两次恢复分别对应上次提交和当前候选，分为根修复与共享上游重放。交叉改变首次恢复前失败标签、提交后另一目标标签、操作成功率和传播概率。枚举潜在共同原因和三代来源的二值错误，用验证似然独立计算 Q、H 和 R，提交概率及成本用物理分支求和。该核对验证数值正确性，不能替代闭环配对结果。

在项目根目录激活实验环境，使用未占用的前缀串行运行。

```bash
export PYTHONPATH=src
python -m pytest -q
policies="risk_joint_zero order_safe retry_stop retry_local retry_total retry_damage retry_preserve"
common=(--profiles derived --topologies fanout random_dag --policies $policies --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional --trace)
python -m dav.benchmark "${common[@]}" --episodes 2 --seed 1071 --workers 2 --output results/retry_v0913_smoke1071.csv
python scripts/score_retry.py results/retry_v0913_grid.jsonl
python -m dav.benchmark "${common[@]}" --episodes 120 --seed 61 --workers 40 --output results/retry_v0913_dev61.csv
python -m dav.benchmark "${common[@]}" --episodes 240 --seed 62 --workers 40 --output results/retry_v0913_dev62.csv
```
