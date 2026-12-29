# DAV 开放式意图实验复算

[结果与下一步](DAV_open_results.md) · [预登记](DAV_open_protocol.md) · [oi37](open/oi37.json) · [oi38](open/oi38.json) · [交叉回放](open/transfer.json)

GitHub 研究分支 research/dav-live-v0.11.38 含 v37 的完整历史。先更新 GitHub，再在 407-server 的原目录 `~/agent/agent-research` 核实工作树和当前分支，拉取后逐次对比 SHA。服务器未进行代码开发。实验原始记录和作业日志留在该仓库 results 目录，没有公开客户级别的对话。仓库内的聚合记录不能代替原始数据。

|里程碑|GitHub|验证|
|---|---|---|
|上次研究|[654d670](https://github.com/jianhui12/agent-research/commit/654d670a128f411d99242a0c01ce1a7da0e0a3bb)|v36 离线原型|
|预登记|[9e8b654](https://github.com/jianhui12/agent-research/commit/9e8b654f1c21c40fa2ba1d2a40cb15e3f75f20f5)|分组与门槛，1 项分组测试通过|
|oi37 执行|[a332683](https://github.com/jianhui12/agent-research/commit/a33268398720fbcb61a8287364d3b0e856c1fc8c)|259 项通过，首次模型交互|
|v37 分析|[405c00d](https://github.com/jianhui12/agent-research/commit/405c00d5cebe82b80fd87b16565309d09bf557b7)|267 项通过，受控交易与分阶段检验|
|oi38 执行|[d1fc641](https://github.com/jianhui12/agent-research/commit/d1fc641a2ba1f451f204167c5e386f613ee7bcf1)|303 项通过，双件受控检验与同组探索|
|交叉验证|[169b560](https://github.com/jianhui12/agent-research/commit/169b560170bed73966c6664630f3063fbb2b30e5)|305 项相关测试通过，完整回归 1,382 项通过，用时 163.10 秒|

## 执行记录

|批次|进程号|开发用户 × 策略|开发耗时秒|累计 GPU 秒|实际调用 / 共享调用|克隆逐题一致|
|---|---:|---:|---:|---:|---:|---:|
|oi37|1358268|10 × 13|390.221|1175.549|608 / 642|10/10|
|oi38|1390779|10 × 11|356.643|1113.744|578 / 405|10/10|

两批离线双卡合计 0.636 GPU 小时，含预热和单独冒烟。模型指纹一致，见各 JSON 中的 metrics.models。qwen3:8b、gemma2:9b、mistral:7b 和 phi4-mini:3.8b 均来自现有本地推理池。每次使用项目锁，结束后关闭本批推理池。程序异常文件均 0 行。工具业务错误仍然计入 metrics.arms.errors。独立续跑在首次成功读取订单后分支，两批各 9 名用户触达。它们不增加独立样本量。

环境为固定仓库 `results/external_tau_59a200c`，模型目录 `results/dav_tau_models_162`，镜像 `sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd`。用户排序种子 11307，执行种子 11207。单写入池的 36 人中排除前期已分配的 25 人后余 11 人。先独立冒烟 1 人，另 10 人开发。两批按同一用户索引逐一核实。每个策略使用独立环境，完全相同的前缀按首次真实耗时收费，不使用磁盘响应缓存。每题最多额外两次提案或裁决。

入口为 dav.tx_trial --intent，先 --phase smoke --n 1，再 --phase dev --n 10。每批在 results/dav_live_ 加批次名下输出，冒烟加后缀 _smoke，运行命令留在相邻 .job 文件。以下为策略顺序，每题实际运行时按种子置换。原目录与历史输出不覆盖。

```text
oi37 --arms plain v33 v35 proto37 front37 passive37 one37 fixed37 freeze37 clone_v37 fresh_1_v37 fresh_2_v37 v37
oi38 --arms plain v35 v37 flat38 passive38 fixed38 freeze38 clone_v38 fresh_1_v38 fresh_2_v38 v38
```

|面板|panel.jsonl 的 SHA-256|
|---|---|
|oi37|`b936005d86b2f600fa507d5bb51bdec962da1311b4b37daff8183db9daa1acff`|
|oi38|`72ee5d8bb2c9bc93ba20514e619ce615f88946c1351f1519d7f2cea302a09dc0`|
|oi37_smoke|`57760a6cc25473c8531c8d4488a4babb7da2f7d15ba37562f988ec6c3af1291c`|
|oi38_smoke|`2864869b11aeb1e3dfe46838c12aa047372ea28bfea6d7f80732e9992973b5fb`|

## 原目录离线复核

以下命令在分支与 GitHub 最新提交一致且没有其他实验运行时使用。只重放已完成轨迹和受控情景，不启动模型、打开留出面板或访问云模型。完整复算需要服务器上的固定版 τ-bench、依赖和原始面板。

```bash
set -eu
cd ~/agent/agent-research
git status -sb
test "$(git branch --show-current)" = research/dav-live-v0.11.38
git diff --quiet
git diff --cached --quiet
exec 9>results/.dav_iterations.lock
flock -n 9
git fetch origin research/dav-live-v0.11.38
git merge --ff-only origin/research/dav-live-v0.11.38
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/research/dav-live-v0.11.38)"
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m pytest -q
.venv/bin/python -B -m dav.open_sample
for name in oi37 oi38
do
  sha256sum "results/dav_live_$name/panel.jsonl"
  .venv/bin/python -B -m dav.open_audit "$name"
  .venv/bin/python -B -m dav.open_audit "$name" --replay
  .venv/bin/python -B -m dav.open_path "$name"
done
.venv/bin/python -B -m dav.open_control
.venv/bin/python -B -m dav.open_multi_control
.venv/bin/python -B -m dav.open_transfer
```

## 归档字段

- metrics 是 open_audit 的输出。details 中的 opened 分开记录问题次数、用户数、新入池、披露、批准和提交。all 包含授权、参考外效果和错误分解。详见[指标](DAV_open_audit.md)。
- replay 为 --replay 对应的官方计分与空操作核验。path 为 open_path 的严格配对区间及分层。synthetic 在两批分别为首套交易情景与第二套换货情景，不是交互轨迹。
- gate 标出主策略的开发门槛。rate 是严格完成至少 40%，beats 要求官方与严格均超过 plain 和 v35，harm 对两者分别最多损害 1 题，off 限参考外效果，tickets 要求无票据失配、确认词警报和追问后的立即写入，time 为 p95 不超过 22 秒。两批均未通过 rate 与 beats。停止后写入、未批准提交等另由轨迹检查排除。
