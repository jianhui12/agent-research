# DAV v0.11.34–36 复算与代码版本

[研究报告](DAV_conflict_results.md) · [预登记](DAV_conflict_protocol.md) · [mc34 汇总](conflict/mc34.json) · [mc35 汇总](conflict/mc35.json) · [v36 离线记录](conflict/preference36.json)

GitHub 研究分支 research/dav-live-v0.11.36 包含前两版及离线验证程序。所有测试与实验都在 407-server 原目录 `~/agent/agent-research` 运行。先核对工作树、分支与 GitHub SHA，再仅快进更新，保留 results 中的原始轨迹和历史输出。未发布客户级对话。汇总 JSON 不足以恢复逐题历史。

| 阶段 | 版本 | 验证内容 |
| --- | --- | --- |
| 开发预登记 | [5a6f6c3](https://github.com/jianhui12/agent-research/commit/5a6f6c33bd94fc1ee4fa647d03b0e4fda7240853) | 冻结样本分配和 ic33 旧轨迹诊断 |
| mc34 | [141692d](https://github.com/jianhui12/agent-research/commit/141692d818d42246847297080f344aff43fd204c) | 主体算法，185 项相关测试通过 |
| 未触发诊断 | [a682963](https://github.com/jianhui12/agent-research/commit/a682963069aa85849d575be00cbc56df12aeea24) | 检查账户回显和 54 格合成反例 |
| mc35 | [b7460ad](https://github.com/jianhui12/agent-research/commit/b7460adbf301f8b77d1e77474100101efe4af8ea) | 只修复局部账户关联，197 项相关测试通过 |
| 核验路径 | [05fd4cc](https://github.com/jianhui12/agent-research/commit/05fd4cca688eabdfa17dfc2e7b9fc3cc481412cb) | 重建实际提问、版本变化和人工压力测试 |
| v36 方法冻结 | [6fb2de8](https://github.com/jianhui12/agent-research/commit/6fb2de86b9fd359358a8dc73d8430b4a37ca4806) | 冻结前未查看独立编制的 30 条回复及答案 |
| v36 首次评分 | [aec6125](https://github.com/jianhui12/agent-research/commit/aec6125a13fa62ada0345119237b7736cf4dbd7a) | 加入原始题目，首次评分 27/30 |
| v36 回归 | [6da845b](https://github.com/jianhui12/agent-research/commit/6da845bf1578d3f5a90db03f3ff8612fab63eed7) | 扩充配送限制，212 项相关测试通过 |

## 交互执行记录

| 批次 | PID | 用户 × 策略 | 运行秒 | 双卡累计 GPU 秒 | 实际模型调用 | 共享调用 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| mc34 | 1245886 | 12 × 12 | 395.538 | 1184.603 | 576 | 1739 |
| mc35 | 1275031 | 12 × 13 | 490.93 | 1374.608 | 683 | 1823 |

GPU 时长包含预热和冒烟，合计 0.711 小时。每批占用独立作业锁，结束时关闭离线推理池。错误日志均为 0 行，工具返回的业务错误另外保留。两批模型摘要一致，详见 metrics.models。采用原始 τ-bench 环境 `results/external_tau_59a200c`，固定模型镜像 `sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd`，使用既有模型目录 `results/dav_tau_models_162`。抽样种子 11307，执行种子 11207。先按用户排除已有开发、留出、外部评测和历史写入，剩余可用单笔用户 36 人，按修改、退货、换货和取消分层分配两个互斥 12 人组和独立冒烟 1 人。仅前一组参与两批开发，未运行 mc36 和原 v30 的 24 人留出组。

入口 dav.tx_trial，选项 --intent，同批先 --phase smoke --n 1，再 --phase dev --n 12，不使用磁盘响应缓存。按种子置换各题实际运行顺序，完整命令在对应 .job 中。每批目录 results/dav_live_ 加批次名，禁止覆盖现存输出。模型和真实计时波动可令同一策略重跑出现分歧。

```text
mc34 --arms plain v33 solo34 same34 pick34 models34 rules34 freeze34 clone_v34 fresh_1_v34 fresh_2_v34 v34
mc35 --arms plain v33 v34 solo35 same35 pick35 models35 rules35 freeze35 clone_v35 fresh_1_v35 fresh_2_v35 v35
```

| 文件 | SHA-256 |
| --- | --- |
| mc34/panel.jsonl | `c5a5653d199edf96f0262b635dde27b653400171be9d27d25518b7101c8d526e` |
| mc35/panel.jsonl | `154929eed8241d13f58d321c9caa55089d1beada67d2524de4a22283751e6014` |
| tests/fixture_preference36.py | `f074da2e02ebf34c96ae9b2a07c4e06fcc38911165a7bd41af5e797c9c5ba432` |

## 原地复核

下列命令不会启动新推理服务。新组重放使用原始面板记录及相同固定数据。每个常规组均重建了工具状态，检查官方满分、终止和时限，另以空操作奖励识别无需变化的目标。逻辑见[审计](DAV_conflict_audit.md)、[逐题分解](DAV_conflict_loss.md)、[动态授权](DAV_conflict_flow.md)。

```bash
cd ~/agent/agent-research
git status -sb
git rev-parse HEAD
git rev-parse origin/research/dav-live-v0.11.36
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum results/dav_live_mc{34,35}/panel.jsonl tests/fixture_preference36.py
for module in conflict_sample conflict_ceiling conflict_probe conflict_profile
do
  .venv/bin/python -B -m dav.$module
done
for batch in mc34 mc35
do
  for module in conflict_audit conflict_entry conflict_flow conflict_loss
  do
    .venv/bin/python -B -m dav.$module "$batch"
  done
  .venv/bin/python -B -m dav.conflict_audit "$batch" --replay
done
.venv/bin/python -B tests/score_preference36.py
.venv/bin/python -B -m dav.conflict_shadow
.venv/bin/python -B -m pytest -q
```

最后版本的 score_preference36.py 输出修复后回归成绩。首次分数对应 aec6125，已在 JSON 中保留。v36 不是新的线上批次，conflict_shadow 只重读 mc35 的四次回复。完整代码和共用入口以 GitHub 分支为准。

定版代码 6da845b 在原工作树通过 1,289 项全库测试，耗时 162.81 秒。日志 results/dav_live_preference36.fulltests.log。测试只覆盖已编写的断言，不是交易成功率证据。实验锁已释放，推理服务已关闭。
