# DAV v0.9.12　恢复顺序与滚动重规划

## 研究问题

已知双末端修复在局部估值上有利，但执行时有时先修末端，再通过上游恢复覆盖刚修过的版本。检验让上游与独立末端在相同的两笔恢复深度下竞争，并将相同的顺序评分用于验证后的条件计划与执行阶段，能否降低全任务成本，减少无新验证下的下游重复重算，并控制大范围回滚。

本轮只改变 v0.9.11 中已经胜出的双末端菜单。保留原验证筛选、恢复优先子树与风险容差。无双末端胜出的普通状态仍按原规则处理。所有决策只读当前可见状态，执行首笔后重新规划。两步计划是局部预测，不强制执行，允许停止、改查和改选来源。

## 候选与定价

设已选双末端为 B、C，均为当前可用目标且没有当前下游。选择一个能提交、单笔成本低于停止、恰好覆盖其中一端的上游源 A。按同一观测下的单步成本排序。若 A 覆盖 B，C 即独立末端。安全组在排序前只保留至多一个当前下游的新增上游源，既有恢复源仍由原策略处理。

### 固定顺序

A、C 的恢复范围互不相交。即使共享更早的父节点，两笔也不互改输入。要求两笔完整提交所需预算按执行顺序可支付，固定尝试两笔的条件期望为

    Q(A→C) = Q(C→A) = Q(A) + Q(C) − L

L 是同一证据下停止的条件损失。第一笔失败也尝试另一笔。相同的计划估值可能因实际重规划得到不同结果。不能将该式用于 A、B，因为 A 会替换 B 的版本。

### 条件顺序

对三个可能首源各自枚举真实的提交和回滚分支。b 为分支，p 为概率，s_b 保留余额和已观测操作结果。其余两个来源按逻辑节点定位到 s_b 的当前版本，再过滤不可支付或不可用的动作。

    Q(u) = Σ_b p_b [λ_r spend_b + min(L(s_b), min_v Q₁(v | s_b))]

若 A 提交，原 B 可能已变为新版本。若先修 B 时同版本重算失败，回滚后 A 不能假设该操作还可重新随机成功。第二笔只剩一次恢复机会，停止与各候选按实际终端损失和支出比较。不得在不同操作历史间复用价格。若验证是假设首步，先写入对应标签并扣除验证预算，验证费在外层计一次。平局保留原方案，新增候选间平价优先上游。

## 消融与验收

| 策略 | 区别 |
|---|---|
| risk_joint_zero | 保留基线 Z |
| boundary_safe | v0.9.11 |
| order_tail | 仅无验证时引入上游优先的固定顺序 |
| order_leaf | 在验证估值和无验证阶段均引入独立末端优先的固定顺序 |
| order_up | 同一菜单，固定上游优先 |
| order_joint | 在两阶段都枚举三个首源的条件顺序 |
| order_safe | 条件顺序，新增上游限至多一个当前下游 |

主比较 order_safe 减 Z，保留所有失败。开发种子 61，环境种子整簇配对重采样 10000 次，随机种子 20261224。只有平均 J 的双侧 95% 百分位区间上界小于零，任务失败数、有害提交数、大范围回滚支出不超过 Z，p95 不超 Z 的 110%，无新验证的下游重复重算支出低于 boundary_safe，且无执行错误或缺失，才进入留出验证。其他比较仅解释机制。大范围指至少两个当前下游。

真实计费重复重算须同时满足事件为 recompute，状态为 succeeded 或 failed，输入版本来自早先提交。另统计输入位于本次 affected 的下游子集及自其生成以来未验证的子集。跳过、阻塞和预算耗尽不计。回滚事务内已支付的重算要计入，但其临时版本不加入已提交集合。以上支出不重复加到 J 上。

## 轨迹

boundary.tail 记录无验证时获选的双笔方案。boundary.orders 按验证对象和标签记录方案，真实执行后只用实际观测到的标签核对首笔。order 或 orders 中的 cover 依次为上游、被覆盖末端、独立末端。固定顺序直接读第二个版本。条件顺序改选时第二个位置为空，须用首笔实际 transaction_status 以及按执行顺序记录的尝试事件三元组匹配 branches 的 status 和 events，再读取 second。匹配后的空值才表示停止。若没有计划，不计作停止。仅比较紧接的动作，不能跳过中间的验证或改选。报告计划数和偏离数，结合全任务指标解释。

## 复现

单测和冒烟通过后，串行执行小图与开发任务。原有 32 个 V1R2 状态复用精确首步表。另建 16 个验证已用尽的 V0R2 状态，A→B 与独立目标 C，B 验证失败，改变 A 先验、恢复预算和非目标下游。两组分开报告。请对新实验使用空闲的输出前缀。

```bash
export PYTHONPATH=src
python -m pytest -q
policies="risk_joint_zero boundary_safe order_tail order_leaf order_up order_joint order_safe"
common=(--profiles derived --topologies fanout random_dag --policies $policies --verification-budgets 5 --recovery-budgets 10 --recovery-semantics transactional --trace)
python -m dav.benchmark "${common[@]}" --episodes 2 --seed 1070 --workers 2 --output results/order_v0912_smoke1070.csv
python scripts/score_order.py results/source_v098_grid.jsonl results/order_v0912_grid.jsonl
python -m dav.benchmark "${common[@]}" --episodes 120 --seed 61 --workers 40 --output results/order_v0912_dev61.csv
```
