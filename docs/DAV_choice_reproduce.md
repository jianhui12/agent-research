# DAV v0.11.44–46 实验复核与运行记录

[研究结果](DAV_choice_results.md) · [原库协议](DAV_choice_protocol.md) · [扩展协议](DAV_choice_extension.md) · [理论与设计](DAV_choice_method.md) · [审计口径](DAV_choice_audit.md) · [前缀分析](DAV_choice_boundary.md)

## 提交与冻结

|GitHub 提交|内容|
|---|---|
|[8a98ea7](https://github.com/jianhui12/agent-research/commit/8a98ea7c56b9fa8361c8e4b39fa181a2b43834c4)|主组预登记|
|[fb54754](https://github.com/jianhui12/agent-research/commit/fb54754276a085ab783c4de6a679fd34cca27908)|原库样本和工具预检|
|[2d410f6](https://github.com/jianhui12/agent-research/commit/2d410f6f873f8670f499d02f3182a64d801bfc95)|容量说明、扩展组登记和商品分区|
|[53d7230](https://github.com/jianhui12/agent-research/commit/53d7230c7cf4bbe5584c7c1b294a0ffc68107a23)|合成新账户与独立复核程序|
|[da83415](https://github.com/jianhui12/agent-research/commit/da83415b96a97c76f15b85b16601840df3a201bf)|价值函数、控制器和交互驱动的首次集成|
|[0931b72](https://github.com/jianhui12/agent-research/commit/0931b724b93d5b0f93e2b2c432ec9b6f0f1358fb)|暂停边界修复及两组正式运行版本|
|[fb7bd23](https://github.com/jianhui12/agent-research/commit/fb7bd23b758e46304d91d10adfd7663324412b29)|只读 v44 前缀分析|
|[3b70da0](https://github.com/jianhui12/agent-research/commit/3b70da0a85142fb7987b2fb7b62a5f40ad5379c0)|v45 面板和检验协议|
|[132888f](https://github.com/jianhui12/agent-research/commit/132888f6b6abf889905668e7ea732d71a5b84fbf)|v45 调度与两类失效处理|
|[b5627ff](https://github.com/jianhui12/agent-research/commit/b5627ffb253079d70ce7528a3f78621675658d4d)|v45 局部敏感性和正式运行版本|
|[56f9fe4](https://github.com/jianhui12/agent-research/commit/56f9fe4e05e5cc44af9536bd2196ac284077da5f)|修正资料回执内部编号可缺省的诊断|
|[07a6908](https://github.com/jianhui12/agent-research/commit/07a6908c14268cfa5c47a7f8f670fd569cdb63e4)|增加各策略完整轨迹的并集上界，最终复核|

从 research/dav-live-v0.11.43 的 9763c73 接续。在 research/dav-live-v0.11.44 上先提交，再由 407-server 的 ~/agent/agent-research 原仓库核验与快进。服务器开始能从 GitHub 取回 43 与 44 的提交，后续重复连接超时。改由本机临时裸仓库仅取 GitHub 研究分支，核对 SHA 后传送增量 Git bundle，原仓库核对包摘要和前置提交再 fetch、快进。服务器没有另建工作目录或直接编辑源码。保留原始交互记录、测试与日志，提交仅含可复算程序及聚合结果。

两组均通过原版工具验证参考可达。主组 54 人和独立扩展 168 人使用完全相同的执行提交。驱动为 dav.tx_trial，正式阶段 dev 代表新构造任务，非原版开发题。角色模型按本地摘要检查，GPU 1 运行无网络模型容器。原库组分配 Gemma 2 9B、Mistral 7B 各 27 个客户，扩展组各 84 个。温度 0。订单、支付、客户答复、审批、实际工具执行和原版终态评分逐臂独立重建。相同前缀按客户共享已见答复和计时，分歧后各自生成。时间为每臂计费秒数，包含相同前缀的统一时间，不能当成七个隔离服务的吞吐基准。

## 原始运行命令

以下为原提交下使用的服务器命令记录。仅供复算核对，不在已有结果路径重复运行。这里的提交核对、测试和冒烟均在正式交互之前，任何一步失败都停止该批。

```bash
set -eu
cd ~/agent/agent-research
test "$(git rev-parse HEAD)" = 0931b724b93d5b0f93e2b2c432ec9b6f0f1358fb
test "$(git branch --show-current)" = research/dav-live-v0.11.44
git diff --quiet && git diff --cached --quiet || exit 1
exec 9>results/.dav_iterations.lock
flock -n 9
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m pytest -q tests/test_choice_policy.py --tb=short
(
set -eu
test "$(git rev-parse HEAD)" = 0931b724b93d5b0f93e2b2c432ec9b6f0f1358fb
set -o noclobber
p=results/dav_live_choice44
test ! -e $p
test ! -e ${p}_pool
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
py=.venv/bin/python
pool=${p}_pool
trial=( $py -Bu -m dav.tx_trial --intent --root results/external_tau_59a200c --pool $pool --arms plain v43 fixed44 blind44 freeze44 clone_v44 v44 )
date -Iseconds > $p.job
git rev-parse HEAD >> $p.job
git branch --show-current >> $p.job
echo ${trial[@]} --phase dev --n 54 --out $p >> $p.job
$py -B -m pytest -q tests/test_choice*.py tests/test_pre*.py tests/test_link*.py tests/test_open*.py tests/test_intent*.py tests/test_conflict*.py --tb=short > $p.tests.log 2>&1
tail -2 $p.tests.log
$py -Bu -m dav.choice_panel > $p.frozen.json
grep -q 2fb3f76bc49b77f50d74867f78b852c0b5390ec92ff5e37edc8eb2a994a52f78 $p.frozen.json
echo FROZEN
$py -Bu -m dav.live_pool --pool $pool --extra results/dav_tau_models_162 --single-device 1 --image sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd > $p.warm.log 2>&1
trap '.venv/bin/python -Bu -m dav.live_pool --pool results/dav_live_choice44_pool --stop' EXIT
echo READY
${trial[@]} --phase smoke --n 1 --out ${p}_smoke > $p.smoke.log 2>&1
tail -1 $p.smoke.log
${trial[@]} --phase dev --n 54 --out $p > $p.log 2>&1 &
pid=$!
echo PID=$pid >> $p.job
echo PID=$pid
wait $pid
tail -1 $p.log
)
(
set -eu
test "$(git rev-parse HEAD)" = 0931b724b93d5b0f93e2b2c432ec9b6f0f1358fb
set -o noclobber
p=results/dav_live_extra44
test ! -e $p
test ! -e ${p}_pool
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
py=.venv/bin/python
pool=${p}_pool
trial=( $py -Bu -m dav.tx_trial --intent --root results/external_tau_59a200c --pool $pool --arms plain v43 fixed44 blind44 freeze44 clone_v44 v44 )
date -Iseconds > $p.job
git rev-parse HEAD >> $p.job
git branch --show-current >> $p.job
echo ${trial[@]} --phase dev --n 168 --out $p >> $p.job
$py -B -m pytest -q tests/test_choice_policy.py tests/test_choice_space.py tests/test_choice_audit.py tests/test_pre_verb.py --tb=short > $p.tests.log 2>&1
tail -2 $p.tests.log
$py -Bu -m dav.choice_extra > $p.frozen.json
grep -q 6bb8aee1bf3b697e7d8176f95abe0b1bee6c923e5140c44fd6d937840566494b $p.frozen.json
echo FROZEN
$py -Bu -m dav.live_pool --pool $pool --extra results/dav_tau_models_162 --single-device 1 --image sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd > $p.warm.log 2>&1
trap '.venv/bin/python -Bu -m dav.live_pool --pool results/dav_live_extra44_pool --stop' EXIT
echo READY
${trial[@]} --phase smoke --n 1 --out ${p}_smoke > $p.smoke.log 2>&1
tail -1 $p.smoke.log
${trial[@]} --phase dev --n 168 --out $p > $p.log 2>&1 &
pid=$!
echo PID=$pid >> $p.job
echo PID=$pid
wait $pid
tail -1 $p.log
)
```

## v45 预检和运行

[后续预登记](DAV_choice_fresh_protocol.md) · [分层规则](DAV_choice_fresh.md) · [两类许可失效](DAV_choice_context.md) · [诊断规则](DAV_choice_block.md)

v44 原库组结束后初步分析，v44 的扩展组尚在运行时，GitHub 登记 v45 新组并提交算法。v44 扩展组完成并复算后才在 407 同一工作树切到 research/dav-live-v0.11.45。核验 b5627ffb 后 173 项专项测试通过，静态重建的 extra44 任务摘要和库摘要不变。fresh45 的 96 笔最终交易和 96 笔备选均使用原工具预检，任务清单和初始数据库摘要分别为 7bee9c24426df043447f7f5b85fdbf5fee4a9240de79a247fcac61221c559d6e、bf22a987c47f24c31106f945f08d6ad3f86ed2c821a206d01cb232d0dab82c7a。603 项关联测试和 1 次既往客户冒烟在正式交互前通过。全量 CPU 回归在同一提交独立运行，1,720 项通过。未按中间得分更换算法。

```bash
cd ~/agent/agent-research
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.45
test "$(git rev-parse HEAD)" = b5627ffb253079d70ce7528a3f78621675658d4d
test "$(git rev-parse origin/research/dav-live-v0.11.45)" = b5627ffb253079d70ce7528a3f78621675658d4d
git status -sb
git diff --quiet && git diff --cached --quiet || exit 2
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>results/.dav_iterations.lock
flock -n 9
test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 22500
(
set -eu
test "$(git rev-parse HEAD)" = b5627ffb253079d70ce7528a3f78621675658d4d
set -o noclobber
p=results/dav_live_fresh45
test ! -e $p
test ! -e ${p}_pool
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
py=.venv/bin/python
pool=${p}_pool
trial=( $py -Bu -m dav.tx_trial --intent --root results/external_tau_59a200c --pool $pool --arms plain v44 fixed45 once45 freeze45 clone_v45 v45 )
date -Iseconds > $p.job
git rev-parse HEAD >> $p.job
git branch --show-current >> $p.job
echo ${trial[@]} --phase dev --n 96 --out $p >> $p.job
$py -B -m pytest -q tests/test_choice*.py tests/test_pre*.py tests/test_link*.py tests/test_open*.py tests/test_intent*.py tests/test_conflict*.py --tb=short > $p.tests.log 2>&1
tail -2 $p.tests.log
$py -Bu -m dav.choice_fresh > $p.frozen.json
grep -q 7bee9c24426df043447f7f5b85fdbf5fee4a9240de79a247fcac61221c559d6e $p.frozen.json
echo FROZEN
$py -Bu -m dav.live_pool --pool $pool --extra results/dav_tau_models_162 --single-device 1 --image sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd > $p.warm.log 2>&1
trap '.venv/bin/python -Bu -m dav.live_pool --pool results/dav_live_fresh45_pool --stop' EXIT
echo READY
${trial[@]} --phase smoke --n 1 --out ${p}_smoke > $p.smoke.log 2>&1
tail -1 $p.smoke.log
${trial[@]} --phase dev --n 96 --out $p > $p.log 2>&1 &
pid=$!
echo PID=$pid >> $p.job
echo PID=$pid
wait $pid
tail -1 $p.log
)
```

以下为同版本全量回归命令。

```bash
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.45
test "$(git rev-parse HEAD)" = b5627ffb253079d70ce7528a3f78621675658d4d
test "$(git rev-parse origin/research/dav-live-v0.11.45)" = b5627ffb253079d70ce7528a3f78621675658d4d
git status -sb
git diff --quiet && git diff --cached --quiet || exit 2
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o noclobber
dest=results/dav_choice45_b5627ffb_full.tests.log
export CUDA_VISIBLE_DEVICES=""
if ! nice -n 15 .venv/bin/python -B -m pytest -q tests --tb=short > $dest 2>&1;then tail -32 $dest;exit 1;fi
tail -4 $dest;sha256sum $dest
```

## 只读复算

主复算由 dav.choice_audit 完成，重新核查任务、分配、调用树、全部路径和非克隆臂的数据库及许可。严格完成与监测事件独立复算。前缀分析为 dav.choice_boundary，行动兑现、首次暂停及覆盖并集为 dav.choice_block。通过已封存的真实日志核对，不再调用模型。v44 两组主复算对应 0931b72，前缀对应 b5627ff。暂停诊断首次运行在 b5627ff，发现身份资料字段问题后保留原输出，改用 07a6908 复算三组。v45 全部终局复算用 07a6908，修订后 26 项审计测试通过。v46 的运行与复算均在 b869052。归档的聚合 JSON 经过缩进，JSON 内 ledger.sha256 对应服务器原始逐账户文件的字节摘要。

```bash
cd ~/agent/agent-research
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for panel in choice44 extra44 fresh45 proof46; do
  .venv/bin/python -B -m dav.choice_audit "$panel"
  .venv/bin/python -B -m dav.choice_boundary "$panel"
  .venv/bin/python -B -m dav.choice_block "$panel"
done
```

原始运行依赖服务器已固定的模型、容器、τ-bench 提交、工具库和本地模拟数据。GitHub 仅保留汇总及源码，逐户复算需要拥有原始轨迹。脚本中的锁、路径和不覆盖检查用于保护已有记录。温度和种子固定仍不能保证在其他设备复现完全相同的时钟或文本。

## 最后一批预检与运行

[预登记和容量修订](DAV_choice_proof_protocol.md) · [模型与算法](DAV_choice_propose.md) · [详细许可语法](DAV_choice_consent.md)

[1e8dc45](https://github.com/jianhui12/agent-research/commit/1e8dc45ef6eebbe25fb6997eb92fd60c742ad171) 登记，随后 [01422ea](https://github.com/jianhui12/agent-research/commit/01422ea78c385ded6bfcc5a03b79b43bdccb701a) 可行性预检失败，没有模型交互。[b869052](https://github.com/jianhui12/agent-research/commit/b86905239fd1e758ff3bfa972f3c2dc9bad78900) 调整修改和换货为双件任务，保留全部账户与目标组合排除条件。模型运行前验证 192 笔目标与备选，四个历史摘要不变。新任务摘要 e675905822ddcfa1f5a3211adf5c29dd0850db77189dc38abd8f0cf199abc637，初始数据库摘要 3ca67344498b1656331170a982f277ca8ae99ee8339e0c820dcf44df8f4ee99d。专项测试 265 项、关联测试 695 项和全量回归 1,812 项通过。不同套件存在重叠，不能累加。

```bash
cd ~/agent/agent-research
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.46
test "$(git rev-parse HEAD)" = b86905239fd1e758ff3bfa972f3c2dc9bad78900
test "$(git rev-parse origin/research/dav-live-v0.11.46)" = b86905239fd1e758ff3bfa972f3c2dc9bad78900
git status -sb
git diff --quiet && git diff --cached --quiet || exit 2
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>results/.dav_iterations.lock
flock -n 9
test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 22500
(
set -eu
test "$(git rev-parse HEAD)" = b86905239fd1e758ff3bfa972f3c2dc9bad78900
set -o noclobber
p=results/dav_live_proof46
test ! -e $p
test ! -e ${p}_pool
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
py=.venv/bin/python
pool=${p}_pool
trial=( $py -Bu -m dav.tx_trial --intent --root results/external_tau_59a200c --pool $pool --arms plain v44 v45 fixed46 short46 freeze46 clone_v46 v46 )
date -Iseconds > $p.job
git rev-parse HEAD >> $p.job
git branch --show-current >> $p.job
echo ${trial[@]} --phase dev --n 96 --out $p >> $p.job
$py -B -m pytest -q tests/test_choice*.py tests/test_pre*.py tests/test_link*.py tests/test_open*.py tests/test_intent*.py tests/test_conflict*.py --tb=short > $p.tests.log 2>&1
tail -2 $p.tests.log
$py -Bu -m dav.choice_proof > $p.frozen.json
grep -q e675905822ddcfa1f5a3211adf5c29dd0850db77189dc38abd8f0cf199abc637 $p.frozen.json
echo FROZEN
$py -Bu -m dav.live_pool --pool $pool --extra results/dav_tau_models_162 --single-device 1 --image sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd > $p.warm.log 2>&1
trap '.venv/bin/python -Bu -m dav.live_pool --pool results/dav_live_proof46_pool --stop' EXIT
echo READY
${trial[@]} --phase smoke --n 1 --out ${p}_smoke > $p.smoke.log 2>&1
tail -1 $p.smoke.log
${trial[@]} --phase dev --n 96 --out $p > $p.log 2>&1 &
pid=$!
echo PID=$pid >> $p.job
echo PID=$pid
wait $pid
tail -1 $p.log
)
```

全量回归在独立 CPU 进程运行。原始任务核验与 v44、v45 使用同一套程序入口。最终报告与图件提交不会改变交互代码。

```bash
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.46
test "$(git rev-parse HEAD)" = b86905239fd1e758ff3bfa972f3c2dc9bad78900
test "$(git rev-parse origin/research/dav-live-v0.11.46)" = b86905239fd1e758ff3bfa972f3c2dc9bad78900
git status -sb
git diff --quiet && git diff --cached --quiet || exit 2
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o noclobber
dest=results/dav_choice46_b8690523_full.tests.log
export CUDA_VISIBLE_DEVICES=""
if ! nice -n 15 .venv/bin/python -B -m pytest -q tests --tb=short > $dest 2>&1;then tail -32 $dest;exit 1;fi
tail -4 $dest;sha256sum $dest
```

## 运行摘要和原始记录核对

|批次|客户数|实时调用|同前缀复用|正式交互秒|推理池秒|完整逐户文件 SHA-256|
|---|---:|---:|---:|---:|---:|---|
|[choice44](choice/choice44.json)|54|1712|2114|1187.965|1382.145|`5109e5c3e15029fe2fd2ed3e2449a59d3994193ae9a147320f7190b8bd20d596`|
|[extra44](choice/extra44.json)|168|5315|6384|3933.656|4156.156|`3a4ee14f335b07b8b2b105180133d2bab85316e418de6d1e02dcde230f5e8f9f`|
|[fresh45](choice/fresh45.json)|96|3277|3569|2445.644|2651.013|`cc1e722a64fe0d1c5b95fb597df2aac5640d685f26cf5e2cbe74dbe2be9650d0`|
|[proof46](choice/proof46.json)|96|3172|4243|2367.784|2575.192|`d44b107078f3c1cb373ca16d03c1b7256b5a8c5a07e7b793e6678c889b8d524c`|

共 13,476 次未命中共享前缀的实时模型调用。四个推理池合计约 2.990 GPU 小时，含启动、冒烟与停止，均已关闭。每个面板磁盘回答缓存计数均为零。同策略克隆逐户一致，不占额外样本数。原始文件在 407-server 的 ~/agent/agent-research/results/dav_live_批次名/panel.jsonl，启动命令、模型与镜像、任务摘要和耗时可按同名前缀检索。保留已完成的原始记录与修订前的离线输出。汇总文件不含客户原话和个人标识。执行测试期间没有修改原始 τ-bench 仓库。

## 从汇总复核图表

[汇总核对测试](../tests/test_choice_results.py)不依赖原始对话，重新检查摘要关联、分母、克隆、严格终点、配对检验和成功并集。图中百分数以每组全部分配客户或标明的组内分母为准。图件由本机 Matplotlib 读取已复核的匿名结果生成，中文字体为微软雅黑。脚本在存在排版核查工具时额外核对各面板对齐。缺少该工具不影响数据处理。图中置信区间为百分位自举，不能以区间是否跨零改写精确检验的结论。

```bash
python figure/plot_choice.py
python figure/plot_opportunity.py
```

[原库与扩展组绘图数据](../figure/choice44.csv) · [四组机制图绘图数据](../figure/opportunity.csv) · [原库与扩展组矢量图](../figure/choice44.svg) · [四组矢量图](../figure/opportunity.svg)
