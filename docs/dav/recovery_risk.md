# DAV v0.9.1 恢复退化风险诊断

这一版只做离线评估，保留 v0.8 的策略选择、事务执行和 J 定义。输入是
benchmark 已经完成的 transactional / joint_v1r1 轨迹。无需再跑原始实验。
在已激活项目虚拟环境的仓库根目录运行，换种子时修改 seed，重跑时换新输出路径。

```bash
mkdir -p results/logs
seed=54
base="results/transactional_evaluation500_seed${seed}"
name="risk_v091_seed${seed}"
nohup python -u -m dav.recovery_risk_diagnostic \
    --manifest "${base}.manifest.json" --trace "${base}.trace.jsonl" \
    --gap 0.5 --workers 8 --output "results/${name}.jsonl" \
    > "results/logs/${name}.log" 2>&1 < /dev/null &
echo $! > "results/logs/${name}.pid"
```

每 100 个 episode 记录进度。全部回放通过后才输出 JSONL 和同名 .summary.json。
不覆盖已有输出，不支持诊断中途续跑。原始 benchmark 的 SQLite 检查点绑定
源码哈希，在 v0.8 分支继续旧任务。新诊断只读 manifest 和 trace。

## 预测接口

```python
from dav.scenarios import ScenarioConfig, make_scenario
from dav.recovery_risk import estimate_recovery_risk

state, objective = make_scenario("fanout", ScenarioConfig(
    recovery_mode="derived", recovery_semantics="transactional",
    verification_budget=5, recovery_budget=10))
state.record_verification("D4@v1", "fail")
risk = estimate_recovery_risk(state, "D1@v1", objective)
print(risk.distribution.p_harm, risk.distribution.expected_degradation)
print(risk.p_commit, risk.p_harm_given_commit, risk.expected_total)
```

- 使用同一个版本图，保留新旧目标与历史验证证据的祖先。精确变量消除同时
  保留新旧输出变量，共享版本只取样一次。旧目标按恢复前可用性计分，失效
  目标只收阻塞损失。分布函数要求 after 是保留历史版本的 before 后继。
- 记旧损失为 X，新损失为 Y。两者仅含目标错误或阻塞损失。成功分支计算
  P(X,Y | 观测, 提交)。操作结果独立于语义真值，所有回滚分支沿用同一个
  X，令 Y=X，按操作枚举路径的实际支出计费。该分解依赖当前合成事务模型。
- loss_pairs 是按本次恢复尝试计算的联合概率表。p_harm=P(Y>X)，
  expected_degradation=E[max(Y-X,0)]，expected_improvement=E[max(X-Y,0)]。
  p_harm_given_commit 是仅在成功提交时的条件概率，提交概率为零时返回 null。
  expected_total=E[Y]+lambda_r*E[本次恢复开销]，对应 V1R1 的终端恢复动作，
  不计历史开销和未来滚动重规划。期望退化与改善之差等于 E[Y]-E[X]。
- 联合查询随保留目标数和中间因子宽度指数增长，默认上限为 18 个二元变量、
  4096 次操作回放。超限抛出 ExactLimitExceeded，未使用抽样替代。

## 诊断口径

每条 JSONL 代表一次实际恢复尝试。先用可观测状态估值，再用环境种子执行记录的
动作并核验图、预算、观测、操作结果和最终真值。realized_delta = Y-X 是该步
的实现损失差，harmed 表示差值为正。这些标签仅在离线评价时使用。
输入数据需与当前合成模型及种子生成方式兼容，源实验及诊断源码哈希各自写入报告。

alternatives 只含日志排名中预计成本低于停止、且比所选恢复动作至多高 gap
的其他恢复动作。默认 0.5 是探索窗口，相当于当前配置中两个单位的加权验证成本。
with_lower_degradation 比较无条件期望退化，不能据此推断改策略后的最终 J。
汇总按尝试和实际提交分别报告均值、Brier 分数、ROC AUC（相同分数按 0.5 计，
分数保留十二位小数，无正例或负例时为 null）。同一 episode 的多次动作有关联，
跨种子汇总时保留 seed、拓扑和 episode 身份。风险估计假定模型参数已知，
需要在独立数据与参数失配环境中再评估。
