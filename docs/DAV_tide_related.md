# DAV v0.11.100 起　能否把旧单核查用作当前的恢复依据

**最可能经得起审查的贡献是一个有时限的资源分配问题。** 旧单核验帮助约束已发生的错误，当期探测决定服务何时可以恢复。若一次取证兼顾两者，它必须赶得上旧单的决策期限，并能区分最近一次可能发生的故障。能共享多少、何时再花一份钱也无法同时满足两项要求，是本轮值得验证的问题。

以下十二项按原文核对。年份按所列刊会或作者稿版本。这里评论方法的重叠与差异，未作系统综述，不能据此确立全球首创。表中建议的对照须以实际试验记录为准。

## 一　已知错例能识别哪些未知风险

| 原始工作 | 已有结论与适用边界 | DAV 需要区分的部分 |
|---|---|---|
| Cai、Ioannidis、Bendavid 与 Tian，2020 作者稿，[Exact Inference for Disease Prevalence Based on a Test with Unknown Specificity and Sensitivity](https://arxiv.org/abs/2011.14423)，§2.1 | 在目标样本、已知阳性和已知阴性的三个独立二项样本下，同时计入测量误差和校准不确定性 | 已知错例估计灵敏度已有成熟先例。业务抽样依赖之前的报警，须解释校准对象如何代表被主动选中的交易 |
| Waudby-Smith 与 Ramdas，JRSS B 2024，[Estimating means of bounded random variables by betting](https://arxiv.org/abs/2010.09686)，§§2–5 | 以混合过程和依赖过去的下注构造置信序列，另处理不放回抽样 | 在检出率固定时可比较同样置信支出下的下端及达到门槛的用量。跨时期直接取历史下端的最大值需要同一参数始终有效 |
| Clerico，2026 作者稿第 2 版，[Sequential testing of conditionally constrained hypotheses](https://arxiv.org/abs/2606.06769)，定理 1 | 对有限维统计量的条件均值落在规定凸集内的假设，给出由可预测仿射因子乘积构成的完备类结果 | 固定风险阈值下，错例与候选的同轮差值属于这类条件矩约束。应论证的是能据业务机制建立什么约束、失配后损失多少功效 |
| Fiedler，2026 作者稿，[Bias and Uncertainty in LLM-as-a-Judge Estimation](https://arxiv.org/abs/2605.06939) | 分析在模型之间共用评审校准时的偏差，给出校准不稳定造成比较方向逆转的实例 | 同一模型跨任务类型、跨可见证据校准也值得质疑。分别报告直接冲突、复杂修订、摘要遮蔽、原稿可见时的漏检和误报 |
| Mondal、Banik、Apurba 与 Al Mahmud，2026 作者稿，[When Can Old Evaluations Certify a New Model? Label-Efficient Release Decisions under Evaluator Drift](https://arxiv.org/abs/2609.32267)，命题 2、定理 3–5 | 仅靠廉价记录不能普遍验证历史误差可否迁移。若迁移界可信，可把误差计入证书。若只能把历史视作建议，可混合历史引导与仅用当前标签的检验 | 这是历史建议与当前放行最直接的先例。DAV 的旧单另有不可撤回的实际错误，须核查旧历史是否还能容纳下一笔，并核算它占用的共同额度 |

[本轮的两种校准方式](DAV_tide_cal.md)需要分开表述。第一种假设已知错例通道有固定但未知的检出率 $c$，再用迁移差额 $\epsilon$ 把其置信下端转给当前订单。第二种对同轮错例的报警 $C$ 与候选报警 $Y$ 作比较，在危险状态要求

$$
E[Y\mid\mathcal H]\ \ge\ d\{E[C\mid\mathcal H]-\epsilon\}.
$$

给定询问前的历史 $\mathcal H$，$d$ 为要防范的真实风险下限。第二种允许同轮相关，避免长期共用固定参数，但仍依赖可迁移的比较关系。若容易识别的错例总能报警、真实难例却全部漏报，则 $C=1,Y=0$ 的序列会持续支持错误的放行。这检验了两路之间的关系，单独把错例样本数加倍无法补足缺失的论据。

建议对[模型盲审](DAV_tide_blind.md)把同一订单键作为配对单位。比较原始需求可见与遮蔽时，应固定待写订单及真实标签。对错单分别统计从漏检到检出、从检出到漏检的配对数，对正确订单再做相同的误报核对。若未返回有效判决，应单列并维持停写。由模板内测得的差值无法给出所有未来客户的条件迁移上限。

## 二　共享一次取证可以省多少成本

| 原始工作 | 已有结论与适用边界 | DAV 需要区分的部分 |
|---|---|---|
| Kaufmann、Cappé 与 Garivier，JMLR 2016，[On the Complexity of Best-Arm Identification in Multi-Armed Bandit Models](https://jmlr.org/papers/v17/kaufman16a.html)，引理 1 | 将自适应抽样的期望次数与两个环境下决策事件概率的相对熵联系起来 | 多个备择对同一参考世界要求多少信息，可从换测度导出。要写清什么行为在各备择下会出错、哪个时点以前必须已区分 |
| Nitinawarat 与 Veeravalli，2015，[Controlled Sensing for Sequential Multihypothesis Testing with Controlled Markovian Observations and Non-Uniform Control Cost](https://arxiv.org/abs/1310.1844)，定理 5.1 | 在受控制的马尔可夫观测和非均匀费用下研究序贯多假设检验的渐近最优性 | 自适应选择单位费用信息量大的来源已有先例。有限复核期、各期配对容量和不同放行时限须实际改变可行域 |
| Russo、Song 与 Pacchiano，AISTATS 2025，[Pure Exploration with Feedback Graphs](https://proceedings.mlr.press/v258/russo25a.html)，定理 1、TaS-FG | 选择某一行动可以揭示其他行动的结果。对固定置信度识别最佳行动推导依赖反馈图的下界和渐近最优采样策略 | 可以一次付费获得多项信息这一点已有直接先例。此处旧证据继续约束已成交历史，当前信息在复发后可能失去区分能力，方向和期限都不同 |
| Federgruen 与 Groenevelt，Operations Research 1986，[The Greedy Procedure for Resource Allocation Problems: Necessary and Sufficient Conditions for Optimality](https://business.columbia.edu/sites/default/files-efs/pubfiles/4071/federgruen_greedy_procedure.pdf)，§§2–4 | 讨论离散资源在分组容量限制下贪心分配最优的结构条件，包括多态拟阵约束 | 将旧单截止时间变成嵌套容量，再按节约率排序，与经典分配问题紧密相关。论文应证明具体统计约束如何归约，注明连续松弛、整数排程及实际停止时刻的差别 |

**一项能排除重复计算的检查。** 在[本轮联合信息下界](DAV_tide_joint.md)中，设某次共享查询返回 $(H,L)$，分别涉及历史和当前交易。对同一对参考、备择分布 $P,Q$，其相对熵满足

$$
D(P_{H,L}\Vert Q_{H,L})=
D(P_H\Vert Q_H)+E_{P_H}D(P_{L\mid H}\Vert Q_{L\mid H}).
$$

若 $L$ 只是相同的旧结论，第二项为零。若只改变当前故障的备择在取证后才分叉，先前观测对这个备择的信息也是零。反之，一次询问可在两个不同的备择约束里各有贡献，实际费用只发生一次。把每次查询对所有备择的散度相加并视作有用总信息，会掩盖最难区分的那一个备择。

**建议的最强优化对照。** 固定每轮潜在答复、历史认证截止点、联合取证容量和单位费，在同一小实例上对比穷举、带截止条件的最小费用流及忽略时效的配置。另列仅用独立抽取的成本。给出取得严格节约与完全没有节约的两类例子。若优化变量是参考世界下的期望取样量，求得的是必要费用的最优松弛值。要宣称在线策略达到它，仍需构造实际可停止、可服务并且同时满足两种风险的策略。

## 三　失效、解除隔离与用户授权有不同的时间点

| 原始工作 | 已有结论与适用边界 | DAV 需要区分的部分 |
|---|---|---|
| Zhang、Cai、Yu 与 Simeone，ICML 2026，[Prediction-Powered Risk Monitoring of Deployed Models for Detecting Harmful Distribution Shifts](https://proceedings.mlr.press/v306/zhang26g.html)，§§2–3 | 组合合成标签和少量真实标签，给运行期平均风险建立可随时查看的下界，以发现恶化 | 报警需要证明风险高，恢复需要有证据排除高风险。连续一段时间的均值也可能掩盖刚发生的故障。若只有人工注入的错例，不应把它们称为随机抽到的真实交易标签 |
| Sahu 与 Wells，2026 作者稿第 2 版，[The Price of Current-Effect Inference in Nonstationary Multi-Armed Bandits](https://arxiv.org/abs/2610.29982)，定义 1、§3 | 在均值满足 Hölder 平滑条件时，研究各时刻当前干预效应的同时覆盖、区间精度和动态遗憾代价 | 当前风险的时间折损必须说明依据。若允许跳变，平滑界失效。若限定变化速度，可在相同假设下比较固定窗口与按年龄计入漂移误差的方法 |
| Santos-Grueiro，2026 作者稿第 2 版，[Temporary Authority, Permanent Effects: Commit-Time Authorization for LLM Agents](https://arxiv.org/abs/2607.10487) | 在行为生效时检查仍有效的授权、前提、依赖和具体行为，包含原子验证或消费限时单次许可的机制 | 提交时检查和一次一签已有直接先例。DAV 还要说明核验所得的统计证据如何过期，用户修订后哪些旧信息仍能用于账本，哪些不能用于授权 |

建议分别标记最后一次有效采样、报告送达、故障复发、解除隔离、用户最后修订、实际写入六个时间。证据年龄从采样开始计，不能在报告送达时清零。还要按流分别统计以下情形。

1. 从隔离至开放持续危险，此时检验本身可能误开。
2. 隔离后才有新故障，开放时仍危险，需要检查旧证据是否不当地延长了有效期。
3. 开放时正常，在写入前或后才有新故障，需要测量发现延迟及实际误写。
4. 通道仍可用，但订单内容、客户许可或配送版本发生变化，需要检查写入接口是否拒绝旧许可。

若最后一份取证结束后允许任意突变，且在写入前没有新的可辨识信息，正常与突变两条路径可以具有完全相同的可见历史。计时器可以缩短暴露期，单靠计时器无法证明放行瞬间安全。即使有新授权，用户若只看到了共同出错的摘要，也无法替代独立核实。

## 论文主张应当接受的检验

最有说服力的对照保留同样的候选生成、重签机制、报警器、样本延迟与总费用，依次改变校准是否分层、是否共享、是否允许取证期间的新故障。重点报告每万到访的实际误写、至少一次危险解锁的流比例、完整成功率、实付核查量和恢复等待时间。若改进仅来自增加独立真值额度，应据实归因于证据供给。若控制器从未见过能区分两个世界的证据，则应直接报告识别边界。
