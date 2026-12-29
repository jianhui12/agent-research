# DAV v0.11.47–49 复核指南

## 版本与运行边界

|验证组|事前锁定|正式执行与主复算|关联测试通过|全仓测试通过|
|---|---|---|---:|---:|
|lattice47|[5904bbe](https://github.com/jianhui12/agent-research/commit/5904bbe9c3d1889f7b697d12b31e35bb9783fefe)|[e7d1685](https://github.com/jianhui12/agent-research/commit/e7d16855f7e555759810b4ac0c1a0e837196faa9)|336|1883|
|field48|[a731b7e](https://github.com/jianhui12/agent-research/commit/a731b7ecaabc2f5aee880989a307e338dfa29faa)|[a888b38](https://github.com/jianhui12/agent-research/commit/a888b380a87bde8dfa1a3ddc2866b8375d33510b)|368|1915|
|closure49|[ceae6d6](https://github.com/jianhui12/agent-research/commit/ceae6d6dc3b7a3951f70cc16ed55615dd1bf2bf7)|[8bd20da](https://github.com/jianhui12/agent-research/commit/8bd20da8467663cdb1b241c3240eb7d9e5220416)|376|1923|

各版本先在 GitHub 研究分支提交，在 407-server 的 ~/agent/agent-research 原目录核对原分支、跟踪状态、已跟踪改动，再获取最新研究提交并核对完整 SHA。407 直连 GitHub 在本轮间歇性超时，改从本机临时 Git 裸仓库获取同一 GitHub 分支，使用只含增量的 Git bundle 中转。服务器先验包和 SHA-256，再将 Git 远程跟踪引用快进至已核验提交。保留原 results/ 和上次实验，不直接编辑服务器源文件。补充复核执行于 [6fba82b](https://github.com/jianhui12/agent-research/commit/6fba82bd5f3154aa51925484c52c517a9efee228)。

## 任务、预算和推理

使用 [τ-bench](https://arxiv.org/abs/2406.12045) 零售环境的固定版本 59a200c、原工具和原终态评分器。每组 192 名新增合成客户，不使用旧 12 人和 24 人保留集。经独立数据库副本验证每项任务的初、末方案均可执行。账户和目标排除详见[第一组](DAV_lattice_panel.md)、[第二组](DAV_lattice_field.md)、[第三组](DAV_lattice_close.md)。客户分配、任务种子、运行顺序和交易前提在各组内配对。组间共享目录、任务模板和模拟机制。独立指新账户、独立交易样本及在分组揭盲前固定代码。跨臂共用相同客户前缀，不可将轨迹数当成独立人数。后两轮设计参考了已结束的前轮结果。

每组各有 96 位 Gemma 2 9B 和 Mistral 7B 模拟客户，10 步及 18 步各 96 人，延迟提供一项要求与预设改口各 96 人。逐策略按既有 20 秒计费预算运行。各组使用相同的单卡本地模型池，实际均为 GPU 1。固定模型摘要在各 JSON 的 ledger.models 中，含另外两种工具代理相关模型。温度 0，无外部答案缓存。相同前缀的生成和计时按原协议复用，未用独立服务吞吐量解释。组内克隆有 192/192 条与目标策略一致。每组 7 臂含 1 个克隆，合计 4,032 条完整评估轨迹，非克隆 3,456 条。模型调用只统计正式评估，未把预热和冒烟加进来。

|组|实时调用|共享调用|正式交互秒数|推理池 GPU 秒数|
|---|---:|---:|---:|---:|
|lattice47|8020|5595|6156.302|6383.695|
|field48|6073|6970|4585.157|4815.948|
|closure49|6805|6528|5271.729|5494.280|

实际推理池合计 4.637 GPU 小时，不含等待空闲显卡、回归和离线复算。每组独立推理前均有原工具预检、测试及单独冒烟，正式错误日志为空。三次主复算逐臂恢复数据库并重新验证许可与目标写入，三个空操作对照各为 0/192。运行环境及硬件时钟可能影响其他时间的复现。

## 如何复核

主数据文件在 407-server 的 results/dav_live_组名/ 下。panel.jsonl 包含逐客户完整路径，另有 manifest.json、summary.json、errors.jsonl，模型运行及关闭见对应的 _pool/。原始数据仅留服务器。仓库保留脱敏汇总，重新序列化可能改变键序和小数表示。下方审计摘要对应服务器原始字节，ledger.sha256 对应逐户日志。可先用匿名材料自检，命令在 GitHub 完整仓库根目录运行。

```bash
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m pytest -q tests/test_lattice_archive.py tests/test_lattice_compare.py
```

下列命令仅对有相应原始记录的环境适用。正式任务名沿用驱动的 dev 选项，业务上是本次全新的独立样本。新实验依赖本地已有模型、容器和数据。避免覆盖已有路径，历史交互无需重跑。各组模型推理后在原执行提交运行对应主复核，最后在 6fba82b 上做补充分析。

```bash
.venv/bin/python -B -m dav.lattice_audit lattice47
.venv/bin/python -B -m dav.lattice_audit field48
.venv/bin/python -B -m dav.lattice_audit closure49
.venv/bin/python -B -m dav.lattice_compare
```

核对调用树、一致性、实际工具写入、终态、审批和派发的原始路径，见[审计定义](DAV_lattice_audit.md)和[补充复核](DAV_lattice_compare.md)。配对区间取 5,000 次按独立客户重抽的自举分位数，双侧精确检验以不一致对为条件。三次事前主要比较额外做 Holm 校正。其余消融、分层和事后同载荷分析只用于解释。三个策略组分开报告，绝不以总成功数除以总轨迹作为性能指标。

## 冻结摘要

### lattice47

- 任务 869a1a45124fd09199b107501562548d3abda24f08d8c85913c51927b16adce7
- 数据库 57e9a8de556700d31942a25abcf0c024b06710ec7c0d569c3c8d001ff77cddd5
- 逐户日志 fe9a61db34d8ef78f70c0df7f4d8323b182df981d11ae1456b5787dac3f16bff
- 服务器原始审计 b2b88bd229c42c04fd64afeae32fba1e946391c2965d5c361ccd500c1cc87ab6

### field48

- 任务 a1ea8f7b612014d5e03a8f4fade8c0c8dcab5edda0de526c5ac281ef00119930
- 数据库 9884f7fc0fb5f852ace0db8a6ee73df403a04479a6c515f8b7268c2c201a7f5b
- 逐户日志 245e7afb2dc3738d48164bfe9357f0b573e6391f7e7805a6b88863c334fa4ecb
- 服务器原始审计 047be46ff747fad7ecb280fee708e792b7fc47cc229e771c22bbe8763679a03d

### closure49

- 任务 3e7910c221422efb5b03f0713d24c58bb3cd461e9a1f8b0c3653942a89d9cffe
- 数据库 4f20c59e5d9deef2d6d070dd408bccbeb40113525b9b2c53baccc9b8f01a0621
- 逐户日志 8e610dc53d76e4d79f312db13f986cc2f348d276970199f2e05c1f3d4b24d143
- 服务器原始审计 a2de0e90da82e42643bd25c63c21c8017199c00ec06adbb6e64cf4d58d863edc

## 环境中实际使用的命令记录

以下三个独立命令块依次对应各自执行提交。需要 Bash、flock、原始模型依赖、尚未使用的输出路径和已核对的对应分支。命令保留防覆盖与锁定措施。第二组等待显卡后才预热。不要把三个历史提交当成同一工作树同时运行。

```bash
# lattice47 · e7d16855f7e555759810b4ac0c1a0e837196faa9
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.47
test "$(git rev-parse HEAD)" = e7d16855f7e555759810b4ac0c1a0e837196faa9
test "$(git rev-parse origin/research/dav-live-v0.11.47)" = e7d16855f7e555759810b4ac0c1a0e837196faa9
git status -sb
git diff --quiet && git diff --cached --quiet || exit 2
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>results/.dav_iterations.lock
flock -n 9
test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 22500
(
set -eu
test "$(git rev-parse HEAD)" = e7d16855f7e555759810b4ac0c1a0e837196faa9
set -o noclobber
p=results/dav_live_lattice47
test ! -e $p
test ! -e ${p}_pool
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
py=.venv/bin/python
pool=${p}_pool
trial=( $py -Bu -m dav.tx_trial --intent --root results/external_tau_59a200c --pool $pool --arms plain v46 local47 noask47 freeze47 clone_v47 v47 )
date -Iseconds > $p.job
git rev-parse HEAD >> $p.job
git branch --show-current >> $p.job
echo ${trial[@]} --phase dev --n 192 --out $p >> $p.job
$py -B -m pytest -q tests/test_lattice*.py tests/test_choice*.py --tb=short > $p.tests.log 2>&1
tail -2 $p.tests.log
$py -Bu -m dav.lattice_panel > $p.frozen.json
grep -q 869a1a45124fd09199b107501562548d3abda24f08d8c85913c51927b16adce7 $p.frozen.json
grep -q 57e9a8de556700d31942a25abcf0c024b06710ec7c0d569c3c8d001ff77cddd5 $p.frozen.json
echo FROZEN
$py -Bu -m dav.live_pool --pool $pool --extra results/dav_tau_models_162 --single-device 1 --image sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd > $p.warm.log 2>&1
trap '.venv/bin/python -Bu -m dav.live_pool --pool results/dav_live_lattice47_pool --stop' EXIT
echo READY
${trial[@]} --phase smoke --n 1 --out ${p}_smoke > $p.smoke.log 2>&1
tail -1 $p.smoke.log
${trial[@]} --phase dev --n 192 --out $p > $p.log 2>&1 &
pid=$!
echo PID=$pid >> $p.job
echo PID=$pid
wait $pid
tail -1 $p.log
)
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.47
git diff --quiet && git diff --cached --quiet || exit 2
test "$(git rev-parse HEAD)" = e7d16855f7e555759810b4ac0c1a0e837196faa9
test "$(git rev-parse origin/research/dav-live-v0.11.47)" = e7d16855f7e555759810b4ac0c1a0e837196faa9
test -f results/dav_live_lattice47_pool/closed.json
test ! -s results/dav_live_lattice47/errors.jsonl
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o noclobber
dest=results/dav_live_lattice47.audit_e7d1685.json
nice -n 15 .venv/bin/python -B -m dav.lattice_audit lattice47 > "$dest"
wc -c "$dest";sha256sum "$dest"
```

```bash
# field48 · a888b380a87bde8dfa1a3ddc2866b8375d33510b
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.48
test "$(git rev-parse HEAD)" = a888b380a87bde8dfa1a3ddc2866b8375d33510b
test "$(git rev-parse origin/research/dav-live-v0.11.48)" = a888b380a87bde8dfa1a3ddc2866b8375d33510b
git status -sb
git diff --quiet && git diff --cached --quiet || exit 2
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>results/.dav_iterations.lock
flock -n 9
get_device(){
 for d in 1 0; do
   if test "$(nvidia-smi -i "$d" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 23000; then
    echo "$d";return 0
   fi
 done
 return 1
}
(
set -eu
test "$(git rev-parse HEAD)" = a888b380a87bde8dfa1a3ddc2866b8375d33510b
set -o noclobber
p=results/dav_live_field48
test ! -e $p
test ! -e ${p}_pool
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
py=.venv/bin/python
pool=${p}_pool
trial=( $py -Bu -m dav.tx_trial --intent --root results/external_tau_59a200c --pool $pool --arms plain v46 v47 all48 freeze48 clone_v48 v48 )
date -Iseconds > $p.job
git rev-parse HEAD >> $p.job
git branch --show-current >> $p.job
echo ${trial[@]} --phase dev --n 192 --out $p >> $p.job
$py -B -m pytest -q tests/test_lattice*.py tests/test_choice*.py --tb=short > $p.tests.log 2>&1
tail -2 $p.tests.log
$py -Bu -m dav.lattice_field > $p.frozen.json
grep -q a1ea8f7b612014d5e03a8f4fade8c0c8dcab5edda0de526c5ac281ef00119930 $p.frozen.json
grep -q 9884f7fc0fb5f852ace0db8a6ee73df403a04479a6c515f8b7268c2c201a7f5b $p.frozen.json
echo FROZEN
echo WAITING
until dev=$(get_device); do sleep 45;done
test "$(git rev-parse HEAD)" = a888b380a87bde8dfa1a3ddc2866b8375d33510b
git diff --quiet && git diff --cached --quiet || exit 2
echo device=$dev >> $p.job
echo device=$dev
$py -Bu -m dav.live_pool --pool $pool --extra results/dav_tau_models_162 --single-device $dev --image sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd > $p.warm.log 2>&1
trap '.venv/bin/python -Bu -m dav.live_pool --pool results/dav_live_field48_pool --stop' EXIT
echo READY
${trial[@]} --phase smoke --n 1 --out ${p}_smoke > $p.smoke.log 2>&1
tail -1 $p.smoke.log
${trial[@]} --phase dev --n 192 --out $p > $p.log 2>&1 &
pid=$!
echo PID=$pid >> $p.job
echo PID=$pid
wait $pid
tail -1 $p.log
)
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.48
git diff --quiet && git diff --cached --quiet || exit 2
test "$(git rev-parse HEAD)" = a888b380a87bde8dfa1a3ddc2866b8375d33510b
test "$(git rev-parse origin/research/dav-live-v0.11.48)" = a888b380a87bde8dfa1a3ddc2866b8375d33510b
test -f results/dav_live_field48_pool/closed.json
test ! -s results/dav_live_field48/errors.jsonl
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o noclobber
dest=results/dav_live_field48.audit_a888b38.json
nice -n 15 .venv/bin/python -B -m dav.lattice_audit field48 > "$dest"
wc -c "$dest";sha256sum "$dest"
```

```bash
# closure49 · 8bd20da8467663cdb1b241c3240eb7d9e5220416
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.49
test "$(git rev-parse HEAD)" = 8bd20da8467663cdb1b241c3240eb7d9e5220416
test "$(git rev-parse origin/research/dav-live-v0.11.49)" = 8bd20da8467663cdb1b241c3240eb7d9e5220416
git status -sb
git diff --quiet && git diff --cached --quiet || exit 2
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
exec 9>results/.dav_iterations.lock
flock -n 9
test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 23000
(
set -eu
test "$(git rev-parse HEAD)" = 8bd20da8467663cdb1b241c3240eb7d9e5220416
set -o noclobber
p=results/dav_live_closure49
test ! -e $p
test ! -e ${p}_pool
nvidia-smi --query-gpu=index,memory.free,utilization.gpu --format=csv
py=.venv/bin/python
pool=${p}_pool
trial=( $py -Bu -m dav.tx_trial --intent --root results/external_tau_59a200c --pool $pool --arms plain v47 v48 direct49 freeze49 clone_v49 v49 )
date -Iseconds > $p.job
git rev-parse HEAD >> $p.job
git branch --show-current >> $p.job
echo ${trial[@]} --phase dev --n 192 --out $p >> $p.job
$py -B -m pytest -q tests/test_lattice*.py tests/test_choice*.py --tb=short > $p.tests.log 2>&1
tail -2 $p.tests.log
$py -Bu -m dav.lattice_close > $p.frozen.json
grep -q 3e7910c221422efb5b03f0713d24c58bb3cd461e9a1f8b0c3653942a89d9cffe $p.frozen.json
grep -q 4f20c59e5d9deef2d6d070dd408bccbeb40113525b9b2c53baccc9b8f01a0621 $p.frozen.json
echo FROZEN
$py -Bu -m dav.live_pool --pool $pool --extra results/dav_tau_models_162 --single-device 1 --image sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd > $p.warm.log 2>&1
trap '.venv/bin/python -Bu -m dav.live_pool --pool results/dav_live_closure49_pool --stop' EXIT
echo READY
${trial[@]} --phase smoke --n 1 --out ${p}_smoke > $p.smoke.log 2>&1
tail -1 $p.smoke.log
${trial[@]} --phase dev --n 192 --out $p > $p.log 2>&1 &
pid=$!
echo PID=$pid >> $p.job
echo PID=$pid
wait $pid
tail -1 $p.log
)
set -eu
test "$(git branch --show-current)" = research/dav-live-v0.11.49
git diff --quiet && git diff --cached --quiet || exit 2
test "$(git rev-parse HEAD)" = 8bd20da8467663cdb1b241c3240eb7d9e5220416
test "$(git rev-parse origin/research/dav-live-v0.11.49)" = 8bd20da8467663cdb1b241c3240eb7d9e5220416
test -f results/dav_live_closure49_pool/closed.json
test ! -s results/dav_live_closure49/errors.jsonl
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -o noclobber
dest=results/dav_live_closure49.audit_8bd20da.json
nice -n 15 .venv/bin/python -B -m dav.lattice_audit closure49 > "$dest"
wc -c "$dest";sha256sum "$dest"
```
