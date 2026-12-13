# Efficient Joint-DAV v0.7：证据状态合并与完美信息界

## 1. 版本定位与改动范围

基于 `research/dav-joint-recovery-v0.6`，新建 `research/dav-efficient-joint-v0.7`。保留 v0.6 的 JointPlanner、强制恢复策略、RecoveryEngine、ExactBelief、隐藏真值隔离、随机数及成本模型。只新增高效联合规划器、界计算器、策略注册、统计字段、回归测试与本文档。

本阶段目标是：在**相同的固定搜索深度、动作空间、资源预算和模型假设**下，减少冗余搜索而不改变最优期望成本。不是通过剪掉低单步信息价值的验证、改变目标函数、修改恢复概率或引入风险惩罚来提高实验表现。

## 2. 优化一：固定图证据状态合并

设 s=(G,O,M,Bv,Br)，h/k 分别为剩余验证/恢复宏动作搜索深度。在一段没有发生 Recover 的验证子树中，G（完整版本图、当前版本映射及可用性）、M（历史操作结果）和 Br 固定；Verify 只增加按版本编号记录的二元证据 O，扣除 Bv。

因此在该固定结构作用域内，动态规划键为：

    (h, k, Bv_remaining, sorted(O.items()))

相同的证据、余额及剩余深度对应相同的后验、可行动作集合、未来转移分布和成本函数，因此由 Bellman 递推归纳可知剩余最优值相同。使用精确浮点余额作为键，不把不同预算粗略舍入成相同值。只缓存剩余最优值及最优动作，不缓存已支付的历史成本。恢复后新建作用域；不跨不同版本图、不同操作结果或不同恢复预算复用键。

对于 n 个可验证版本、恰好 h 次验证、所有顺序和二元标签均可行的理想上界（h<=n）：

    普通树叶节点 = 2^h * n!/(n-h)!
    不同证据状态 = 2^h * C(n,h)

两者相差 h!。实际状态数还受预算、零概率标签、历史版本及恢复分支影响。浮点预算的扣减顺序也可能导致某些数学等值的状态未合并，属于保守处理，不应将上界当作实测加速。

缓存仅在一次 decide 调用中生效。默认最多插入 50,000 个 DP 条目，达到上限后不再插入新条目，但继续完整精确搜索。原有 max_search_states 和恢复枚举上限仍然生效。

## 3. 优化二：单恢复子问题的完美信息下界

### 3.1 定义

令 X 为当前图中所有已有版本的潜在二元错误赋值（包括历史版本），O 为已观察验证标签。设最多剩一次 Recover 宏动作，即 k=1。Stop 与所有源恢复可行的节点构成固定终端决策集合 A。令：

    C_stop(x) = 给定 x 时的当前终端损失
    C_u(x) = E_omega[lambda_r*c_r(omega) + E_new[L_terminal | x,omega]]
    m(x) = min_{a in A} C_a(x)
    PI(s) = E_{X|O}[m(X)]

omega 为恢复操作结果（包括源失败、级联阻断等），new 为未来新增版本的随机错误。计算 PI 时只给一个理论上的决策者免费提供当前已有版本的完整 X，**仍不知道未来操作结果和新版本错误**。程序对所有可能世界积分，不访问环境真值、ScenarioNoise 或 initial_truth/final_truth。

当前图固定时，结构后继与操作概率不依赖验证标签（沿用 v0.6 的模型假设），故 C_a(x) 可在 Verify-only 作用域中复用；不同证据节点只重新计算 P(X|O)，而非使用相同后验。

### 3.2 正确性与剪枝定理

对于 k=1 的任意可行未来策略，最终在 Stop 或一次 Recover 中选择动作。Recover 之后没有改变输出的动作，纯验证不能降低期望终端损失且具有非负成本。固定 x 时，任何验证历史驱动的最终动作的条件期望成本均不低于 min_a C_a(x)。取全期望且忽略非负验证成本，有：

    PI(s) <= V(h,1,s) <= F(s)
    F(s) = min{L(s), min_u Q_R(s,u)}

其中 F 是不再验证的最优恢复/停止成本。对一个候选 Verify(v)，必须先支付加权验证成本，因此：

    Q_V(h,1,s,v) >= lambda_v*verify_cost(v) + PI(s)

若当前已找到的可行决策成本为 U，且

    lambda_v*verify_cost(v) + PI(s) > U

则该验证动作严格不可能成为最优动作，可以剪除其整棵后续搜索树。这对验证信息互补的情形仍成立，因为免费完整信息已包含任何有限验证可能提供的关于旧世界的信息。**单步信息价值为零不能作为多步剪枝条件；本实现不使用该规则。**

数学上的最优值及严格最优动作不变。数值实现使用保守比较余量 1e-9*max(1,|lower|,|U|)，临界相等的动作不剪。根状态仍计算所有动作的完整 Q 值；剪枝只在内部子问题发生，因此根排名可用于直接逐动作审计。浮点实现可能在理论等价动作间产生微小排序差异，不能预先保证每条实际随机轨迹逐位一致。

### 3.3 计算方法和保护

`joint_information_bound.py`：
- 对已有版本的所有二元错误赋值向量化枚举，使用 Noisy-OR 条件概率乘积计算 log prior。
- 按版本历史观测的条件似然在 log 空间归一化 posterior。
- 对每个可行恢复源的结构后继模板，联合枚举新增版本错误，给定旧世界按新图的 Noisy-OR 条件分布积分；保留共享祖先相关性。
- 对每个假设旧世界先求动作最小值，再按证据后验加权。不得将“最小期望成本”误当作“期望最小成本”。

默认限制：
- 旧版本变量 <=12。
- 旧版本加新版本变量 <=16。
- 每个结构作用域累计世界组合单元 <=2,000,000。

若下界计算超出任一上限，只放弃该作用域的剪枝，继续原有精确 Bellman 搜索；不使用近似下界或 MC 代替精确 Q。原有推断、恢复重放、搜索状态上限超过时仍明确抛出 ExactLimitExceeded，由 Benchmark Runtime 隔离配对组。

本版只在 k=1 且不限直接 Fail 的恢复候选集启用 PI；禁止对 k>1 误用单恢复界。仅直接 Fail 候选集会随 O 变化，当前不对该模式启用 PI，状态合并仍可单独使用。真实模型若操作成功概率依赖隐藏错误或验证标签，或 Verify 改变环境，需重新证明分支复用和界。

PI 世界枚举本身为指数级，可能不适用于历史版本很多的复杂 DAG。即使剪枝减少状态数，构造界也有额外开销和内存占用。需要分别报告状态/重放减少、PI 枚举工作量、墙钟时间和峰值内存；不保证对所有实例加速。该实现是精确参考与安全剪枝原型，不是已证明可扩展的最终算法。

## 4. 条件后续计划日志

新策略的 JointDecision 增加 continuations，只保存根选中动作在所有正概率观测/操作结果下的下一步计划，而不是递归展开整棵搜索树。每项包含：

    probability
    observation
    recovery_events
    verification_remaining
    recovery_remaining
    immediate_cost
    next_action_kind
    next_version_id
    successor_stop_cost
    continuation_cost

根选择 Verify 时，分别记录 Pass/Fail 分支；选择 Recover 时，按完整可观测操作事件序列区分后继。continuation_cost 不包括已经支付的 immediate_cost；它们按分支概率相加应等于根选中动作的 expected_total。旧版策略轨迹格式和接口保持不变，新策略通过 dataclass 自动序列化。

这允许离线把实际观测分支下原计划的下一步与实际滚动重规划比较。出现不一致不自动判定为错误：实际执行时 h/k 窗口刷新，可能合理地改变计划。需结合当时 Q 值、剩余预算和最终恢复行为分析。

## 5. 消融和指标

| 策略 | 结构分支复用 | 证据 DP 合并 | PI 剪枝 |
| --- | --- | --- | --- |
| joint_v2r1_uncached | 否 | 否 | 否 |
| joint_v2r1 | 是 | 否 | 否 |
| joint_v2r1_memo | 是 | 是 | 否 |
| joint_v2r1_bound | 是 | 否 | 是 |
| joint_v2r1_efficient | 是 | 是 | 是 |

所有策略 h=2,k=1、动作空间相同；新策略显式选择，不改变默认策略。新 CSV 指标：

- joint_memo_hits：命中证据 DP 缓存次数。
- joint_memo_entries：实际插入的 DP 缓存条目累计数。
- joint_bound_evaluations：按证据计算 PI 值的次数。
- joint_bound_skips：因额外界计算上限放弃剪枝的作用域数。
- joint_pi_cells：成功构建的 PI 界累计计数单元（不包括未完成构建的部分开销）。
- joint_pruned_verifications：内部安全剪掉的 Verify 候选数。

既有 joint_search_states（包括实际求解状态与终端恢复分支估值次数）和 joint_recovery_replays 保持语义。状态命中不计为再次求解；PI 界内部世界计算不计为 Bellman 状态，因此不能仅凭 search_states 断言总计算量降低。旧策略新增字段为0表示未使用/未记录该优化。

## 6. 服务器验收

    cd ~/agent/agent-research
    source .venv/bin/activate
    git status
    git -c http.proxy=http://127.0.0.1:17890 fetch origin research/dav-efficient-joint-v0.7
    git switch --track origin/research/dav-efficient-joint-v0.7

    python -m dav.joint_demo
    pytest -v tests/test_efficient_joint.py
    pytest -q

新增 18 项（含参数化）测试；如 v0.6 收集 193 项，预计总计 211 项。以服务器实际收集和执行结果为准。理论反例预期仍为 4.52/3.98，以及 4.00/1.70。新增下界解析反例的完美信息期望值为 3.12；B Fail 条件下 PI=26/3，验证 A 的真实期望成本=29/3；B Pass 后 PI=0。随机操作成功率 .9/.95 的反例 PI=.2*13.47+.16*8.3=4.022。

本次未能在当前执行容器直接 clone GitHub（DNS 解析失败），未运行仓库 pytest。用户需先通过回归测试再进行大规模实验。

## 7. 第一批效率验收实验

先复用 seed46 的 diamond/fanout 前5个 Episode，严格比较同模型同深度的五个版本。完整配对组10、策略记录50。使用独立输出名，保留 trace：

    mkdir -p results/logs
    nohup python -u -m dav.benchmark \
        --profiles derived \
        --topologies diamond fanout \
        --policies joint_v2r1_uncached joint_v2r1 joint_v2r1_memo joint_v2r1_bound joint_v2r1_efficient \
        --verification-budgets 5 \
        --recovery-budgets 10 \
        --episodes 5 \
        --seed 46 \
        --workers 4 \
        --progress-interval 5 \
        --trace \
        --output results/efficient_joint_smoke5_seed46.csv \
        > results/logs/efficient_joint_smoke5_seed46.log 2>&1 < /dev/null &
    echo $! | tee results/logs/efficient_joint_smoke5_seed46.pid

    tail -f results/logs/efficient_joint_smoke5_seed46.log

未复用策略可能较慢，先做小样本。续跑仍用原参数与原输出名，加 --resume 并追加日志；因源代码摘要变化，不能直接续跑 v0.6 的检查点。不要覆盖旧 CSV。

验收：50 条记录、0 异常组；在共享状态下检查完整根 Q、最优值、条件计划概率和成本一致。若轨迹不同，诊断是否仅数学等价动作的浮点近似排序。对每种拓扑分别比较累计 search_states、replays、memo_hits、pruned_verifications、PI 工作量和 seconds。seed46 是机制与效率复现样本，不能视为新独立算法性能证据。

通过后再选定优化版，使用更大独立种子和 random_dag 小规模测试。专门的计时实验需要固定 CPU/进程数、重复执行，记录可用内存和峰值内存，避免把同机并行负载差异解释为算法复杂度。

## 8. 投稿定位及后续科学问题

状态合并属于经典动态规划思想；完美信息界也属于经典信息价值/分支限界思想。不能将它们本身宣称为首次发明。待验证的论文贡献是针对带历史版本、相关错误传播、双预算和随机级联重算的模型，推导恢复决策包络及可安全复用/剪枝条件，并通过实际 Agent 任务展示效果。

仍需：更紧且可扩展的界（例如只枚举决定恢复价值的旧版本边界变量，需单独证明）；预算与误差模型敏感性；对比强制恢复与最接近的 Agent 可靠性工作；真实工具输出错误概率的校准和非 oracle 的运行时验证。若精确 PI 开销抵消剪枝收益，应以实测决定是否保留，而非为创新点强行加入算法。
