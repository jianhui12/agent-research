# v0.11.30 复算入口

所有程序都在既有服务器仓库的原目录运行。已完成批次只读。复算不启动推理池，不需要访问云模型。原始对话、模型、任务索引由服务器保存。GitHub 增补的是程序、合成测试、中文记录和脱敏数字。

## 数据与配置

|用途|提交|面板|模型条件|
|---|---|---|---|
|历史验证的事后诊断|927e31ea7f6b0985ae0ebb86b5f8fc72c1985522|txH，36 人|旧日志，没有全量草案|
|历史开发的事后诊断|cdedd121bfb7fb4cad6ada4220423c3bd43934e6|tx29，24 人|同上|
|新开发候选诊断|ad094d78da204f5ccb55bb5b76a64b00f4684afd|sf30，12 人|plain、v14、clone_v29、v29|
|同一批用户的机制实验|044566dcef2ea6e562d90a905c2b9308722b8b67|sf30b，12 人|以 v30 为目标的 11 组，详见方法|
|事后检查程序|f7dfc9907434de41b0d908a6c5c7f6479d95e32a|仅开发面板|增加影子提案和公开字段复算|

τ-bench 版本 59a200c6d575d595120f1cb70fea53cef0632f6b。使用零售训练任务，Qwen3 8B 执行、Mistral 7B 提议、Phi-4-mini 3.8B 裁决、Gemma 2 9B 模拟客户。两批新开发均按新种子 11307 排面板，模型调用沿用 11207 派生种子，温度零。20 秒、18 步、最多两次额外推理。每批启动前均检查工作树和分支、从 GitHub 快进并核对 SHA、执行相关回归和独立冒烟。比较仅使用同批配对，跨批重复同一客户不能增加样本量。

## 只读复算

```bash
cd ~/agent/agent-research
git status -sb
git rev-parse HEAD
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m dav.suffix_sample
.venv/bin/python -B -m dav.suffix_audit txH tx29 --arms v29
.venv/bin/python -B -m dav.suffix_audit sf30 --arms plain v14 v29
.venv/bin/python -B -m dav.suffix_audit sf30b --arms plain v14 v29 local30 v30
.venv/bin/python -B -m dav.suffix_report sf30 sf30b
.venv/bin/python -B -m dav.suffix_frontier
.venv/bin/python -B -m dav.suffix_exposure
```

suffix_audit 逐行计数，按用户校验是否重复，核对摘要与面板，保留参考写入的列表顺序和重复次数。single_no_write 是 single 的子集。all_structured 在各历史前缀取并集，同一位置的同一载荷只算一次。all_admissible 要求各自出现时通过原前置检查。两者都不能证明有一条同时实现全部操作的可行策略。stage 对每个缺失的参考操作只记一次。source 和 mismatch 可重叠。旧记录的 text 前缀只说明披露模板文本一致，unknown_legacy 包含未记录的潜在候选。

suffix_report 校验面板、请求种子、同一前缀复用的输出摘要与计费时间、终局分数统计、独立续跑和共享重放。配对差及用时差均为最后一臂减去各对照。结果 JSON 中 delta_pp、dt_s 的三个值依次是估计、95% 下限、上限。matched_memory 是状态、剩余预算和已记录内存同时匹配的首次分歧。固定种子下的三路续跑不是独立实验客户。未发出独立调用的情况由 all_called 另计。

suffix_exposure 是看到多笔槽位未触发后追加的解释性检查。按参考操作数分层，区分有没有走到审核门。对第一次进入该门的草案，先扣实际已接受的精确操作，按完整参数、其次按同工具同订单对齐。如果未能对齐，单列未知。对其余参考操作检查客户是否明确说出另一订单号或可区分另一类操作的关键词。按门前、后续仍有动作前缀、未见三类计数。提示词存在不能证明请求明确，未匹配也不能推断客户没说。停止后的文本不产生执行机会。

## 保留与复核

完整面板在 results/dav_live_sf30 与 results/dav_live_sf30b，各有 manifest.json、panel.jsonl、summary.json、errors.jsonl。同名 .job 记录提交、命令和 PID，.log、.tests.log、.smoke.log 记录运行过程。两个推理池由各自作业的退出钩子关闭，耗时以同名前缀加 _pool/closed.json 为准。保留所有历史结果和冒烟面板。复算新数据应使用新的结果路径，原始轨迹不得上传到仓库。
