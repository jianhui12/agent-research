# DAV v0.11.31–33 复算与版本核对

[主报告](DAV_intent_results.md) · [指标](DAV_intent_audit.md) · [授权修订](DAV_intent_guard.md) · [首次披露检查](DAV_intent_pairs.md)

仅在 407-server 的 `~/agent/agent-research` 工作树验证。GitHub 分支 `research/dav-live-v0.11.33` 包含前两版及开关。每次先查状态和分支，抓取 GitHub 分支，核对目标 SHA，仅快进更新。不得覆盖未提交文件或历史输出。原始客户、轨迹与模型留在服务器。这里只归档分组汇总，不能据此重建个人对话。

| 结果 | 实验提交 | PID | 用户 × 策略 | 开发墙钟秒 | GPU 秒（含预热和冒烟） |
|---|---|---:|---:|---:|---:|
| [ic31](intent/ic31.json) | [e86e5f7](https://github.com/jianhui12/agent-research/commit/e86e5f7f0de957d80cc90843587a8d8b4d9278e5) | 1147366 | 12 × 11 | 653.882 | 1673.023 |
| [ic32](intent/ic32.json) | [29c080f](https://github.com/jianhui12/agent-research/commit/29c080fdd7ac5c44f753ffc63d3984e08fafa8ab) | 1180604 | 12 × 10 | 692.501 | 1749.223 |
| [ic33](intent/ic33.json) | [1623a04](https://github.com/jianhui12/agent-research/commit/1623a040bd0bb5c47748b0f58e239f9ea745f279) | 1216204 | 12 × 9 | 412.593 | 1205.228 |

三批总计 1.285 GPU 小时。每次独占实验锁，结束时关闭独立推理池，三份 errors.jsonl 均为 0 行。记录中的工具返回错误仍保留在各策略的 errors 项中。所有提交 SHA 以实际面板为准。合成脚本输出在 ic31 的 controlled 中。补充核查的代码位于实验提交之后。v31 预登记 [b9a0c24](https://github.com/jianhui12/agent-research/commit/b9a0c24b241b5e083a521c44bb2bf74fc0a95136)，v31 审计 [773480e](https://github.com/jianhui12/agent-research/commit/773480e9354befa9e69fbb30fd127d24ffdab265)，跨轮守卫 [f06671a](https://github.com/jianhui12/agent-research/commit/f06671a8aee0fdcfc0c40fce561b72e471270183)，v33 逐题复核 [a227fc8](https://github.com/jianhui12/agent-research/commit/a227fc8a53554eaae0137c8bbf11790189a690ee)。

## 只读重算

原始文件位于 results/dav_live_ic31、results/dav_live_ic32 和 results/dav_live_ic33。依赖目录和外部数据目录沿用原环境。下列程序不重新发起客户模拟，不写回面板。

```bash
cd ~/agent/agent-research
git status -sb
git rev-parse HEAD
git rev-parse origin/research/dav-live-v0.11.33
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum results/dav_live_ic{31,32,33}/panel.jsonl
.venv/bin/python -B -m dav.intent_sample
.venv/bin/python -B -m dav.intent_single
.venv/bin/python -B -m dav.intent_probe
for panel in ic31 ic32 ic33
do
  for module in intent_audit intent_replay intent_failure intent_gaps intent_chain
  do
    .venv/bin/python -B -m dav.$module "$panel"
  done
done
.venv/bin/python -B -m dav.intent_pairs
```

| 面板 | panel.jsonl 的 SHA-256 |
|---|---|
| ic31 | `c568b6a671a96791f46aca61569eb0b1c4f76ab6492b616a2c2101e4dfbc21e5` |
| ic32 | `977def9e57b9497c520cb892868afe64fa9c10b629ebe309cbc8d2d46374f6d1` |
| ic33 | `5c37e592d569fa6f2cc73bb9c908a39ad348348630d2b82b46fb4d974b299ff0` |

intent_audit 支持早期组的新增事件空计数。不同提交增补的零值字段可能影响 JSON 字符串，核对时比较同名指标。intent_replay 复算各主组官方奖励。intent_chain 只在离线评估使用参考。intent_pairs 对 v33 逐题划分。三轮所有主组的重放得分、分层满分与汇总一致。每轮模型摘要见对应 JSON 的 metrics.models。

## 运行配置

数据为 results/external_tau_59a200c，模型服务镜像为 `sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd`，附加模型目录为 results/dav_tau_models_162。入口 dav.tx_trial，使用 --intent，未使用磁盘响应缓存。以每批日志记录的同一组策略先执行 --phase smoke --n 1，通过后 --phase dev --n 12。不得复用已存在的输出目录。运行新的重复实验需要另行区分重跑与新用户评估。

```text
ic31 --arms plain v30 direct31 always31 noRenew31 reset31 actor31 clone_v31 fresh_1_v31 fresh_2_v31 v31
ic32 --arms plain v30 v31 ask32 direct32 reset32 clone_v32 fresh_1_v32 fresh_2_v32 v32
ic33 --arms plain v31 long33 broad33 direct33 clone_v33 fresh_1_v33 fresh_2_v33 v33
```

旧面板复算与新交互使用的版本分别保留。固定分配种子 11307、运行种子 11207。首个成功查单后 fresh 两分支独立继续，clone 在完全相同的前缀共享模型输出。模型生成和真实时钟仍会引入波动。三轮的用户数指不同模拟用户标识，不涉及真人客户。

## 回归记录

407-server 原目录定版 a227fc8，相关测试 135 项通过，全库 1,212 项通过，用时 162.46 秒。命令为 `.venv/bin/python -B -m pytest -q`，日志 results/dav_live_ic33.fulltests.log。前一版守卫实现 f06671a 全库 1,204 项通过。测试通过表示程序满足现有断言，无法替代用户意图的人工标注或业务成功率验证。
