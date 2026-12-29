# v0.11.39–40 实验复算与提交清单

[报告](DAV_link_results.md) · [lk39](link/lk39.json) · [lk39r2](link/lk39r2.json) · [lk40](link/lk40.json) · [受控组](link/controlled.json) · [证据分解](link/evidence.json)

GitHub 研究分支 research/dav-live-v0.11.40。依次在 GitHub 创建研究分支和提交，在 407-server 的原仓库核实工作树、分支、远端最新 SHA。所有代码均由 GitHub 快进拉取。原始客户轨迹、推理池记录、作业命令和错误日志均保留在服务器。只发布聚合数字，不能从这些数字重建逐题对话。

|里程碑|提交|核验|
|---|---|---|
|前一阶段|[24781f9](https://github.com/jianhui12/agent-research/commit/24781f95ef4e80cd93e6e56cc01c9f7ccf832867)|v38 归档|
|v39 预登记|[cf71802](https://github.com/jianhui12/agent-research/commit/cf71802a331cf56fd08b3c92296d2ab20772d60e)|2 项分组测试，旧分配排除 233 个分组标识|
|lk39 执行|[d92bbc8](https://github.com/jianhui12/agent-research/commit/d92bbc8e287334b3556eba5eb38b608b9107cac7)|348 项通过|
|分组复算和 v40 补充预登记|[9a92d7d](https://github.com/jianhui12/agent-research/commit/9a92d7d02a572d4fec020299bf55a0545c91899c)|在读取任何冻结复验成绩前完成|
|lk39r2 执行|[2c2f42c](https://github.com/jianhui12/agent-research/commit/2c2f42c27a2ab33c4c9644d1cdd3253c95c14709)|351 项通过，单卡调度、分组别名与运行后诊断调整，策略代码保持原样|
|lk40 执行|[edaf995](https://github.com/jianhui12/agent-research/commit/edaf9955534db9662ecf729ccacfdddcd614e7b2)|394 项通过|
|交叉诊断|[2d2c425](https://github.com/jianhui12/agent-research/commit/2d2c4254dbcab0e01f0950f083163627b7e42680)|396 项相关测试，1,473 项全库测试通过，用时 164.38 秒|

## 样本、重试和可比性

训练组用户的身份与公开历史记录有关联，旧交互与隔离分配仍完全排除。实际清单逐组核对用户交集为零。三组分别为 12、6、18 人，均单笔交易。lk39 与 lk40 分别抽自 retail/train，均与公开历史写入和 test 数据的用户身份完全重叠。lk39r2 是尚未被旧 DAV 分配且无公开历史写入的 retail/dev 单笔用户，和 test 用户无重叠。没有执行 retail/test 题。各组先做一次单人冒烟，采用同一训练用户，冒烟分数不进正表。

初次 lk39r 在第二个设备资源不足时自动停止，只预热，没有产生任何客户成绩。失败尝试的 closed.json 按原双卡计时口径记 148.874 GPU 秒，实际仅第一张卡预热，不计入成功批次。lk39r2 复用同一抽样与确认机制，运行在空闲设备 1，所有四模型同时核对驻留。冻结复验与迁移组的执行提交不同，主要差异是单卡调度、批次别名和运行后报告，模型与授权逻辑不变。详细说明见[资源调整](DAV_link_pool.md)及[按 split 复算](DAV_link_audit.md)。lk40 也采用单卡。硬件差异可能影响计时和终止，主要比较均在同一批内部进行。

|批次|PID|用户 × 策略|计分运行秒|推理池 GPU 秒|实际 / 共享调用|克隆相同|独立分叉客户|
|---|---:|---:|---:|---:|---:|---:|---:|
|lk39|1456993|12 × 12|497.802|1468.245|792 / 1141|12|10|
|lk39r2|1505446|6 × 12|230.001|417.655|356 / 504|6|5|
|lk40|1524374|18 × 10|587.224|792.644|931 / 615|18|18|

完成的三批推理池合计 0.744 GPU 小时，含预热、冒烟与抽样检查。均已按作业标签关闭，程序异常日志 0 行。工具错误单列。每批克隆逐题一致。独立续跑在首次成功读取订单后分叉，仅用于稳定性检查，不增加用户数。

环境为 results/external_tau_59a200c，镜像 `sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd`，模型目录 results/dav_tau_models_162。各批 qwen3:8b、mistral:7b、gemma2:9b、phi4-mini:3.8b 摘要完全一致，见 metrics.models。抽样种子 11307，执行种子 11207，温度 0。真实计时预算 20 秒、18 步，最多 2 次额外提案或裁决。按用户随机置换策略先后顺序。各环境独立，完全相同前缀复用模型回复并按首次真实时间收费。没有磁盘响应缓存。完成分数需逐臂收集，不能把策略轨迹数当作独立人数。

入口 dav.tx_trial --intent。先 --phase smoke --n 1，再 --phase dev --n 对应人数。完整运行命令见 results/dav_live_ 加批次名的 .job 文件。历史输出不可覆盖。

```text
lk39, lk39r2 --arms plain v35 v38 form39 full39 brief39 now39 freeze39 clone_v39 fresh_1_v39 fresh_2_v39 v39
lk40 --arms plain v38 v39 late40 long40 freeze40 clone_v40 fresh_1_v40 fresh_2_v40 v40
```

|面板|panel.jsonl 的 SHA-256|
|---|---|
|lk39|`f5d2c89b1eafb2b84ce45192c34fdc879dd2e24ba0113aced655a5d22e19d079`|
|lk39r2|`9b810e1747295a5c6350e52b0b932e221db79dfe1fb16770ed9d4b81ab4b5e6b`|
|lk40|`443efbb5dc15999098131eaa96aaf172553a283a146b82de9d02329352181f23`|

## 离线复算

下列命令不运行新客户或重启模型，需有原始面板、原版环境与依赖。先核对 GitHub 分支与 SHA。每个面板均重放官方工具和最终状态、文本要求、空操作得分与严格写入。运行后使用最新分析模块统一复算，历史实验提交保留。

```bash
set -eu
cd ~/agent/agent-research
git status -sb
test "$(git branch --show-current)" = research/dav-live-v0.11.40
git diff --quiet
git diff --cached --quiet
exec 9>results/.dav_iterations.lock
flock -n 9
git fetch origin research/dav-live-v0.11.40
git merge --ff-only origin/research/dav-live-v0.11.40
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/research/dav-live-v0.11.40)"
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m pytest -q
.venv/bin/python -B -m dav.link_sample
for name in lk39 lk39r2 lk40
do
  sha256sum "results/dav_live_$name/panel.jsonl"
  .venv/bin/python -B -m dav.link_audit "$name"
done
.venv/bin/python -B -m dav.link_control --follow
.venv/bin/python -B -m dav.link_evidence
```

各批 JSON 的 metrics 为面板和配对指标，replay 为官方复算和空操作检验，flow 为[披露及执行事件](DAV_link_events.md)。未出现的事件计数为零。gate 的 minimum、dual、harm、off、authorization、p95 分别对应预先设定的严格成功底线、超过各既定基线、严格损害、参考外效果、授权与时限。复验显著性单独判断。受控实验的 --follow 复用原有情景增加 v40 策略，客户收到合并身份问题时仍仅回答身份，不应根据受控组推断合并询问有益。
