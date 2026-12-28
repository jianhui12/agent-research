# v0.11.31 复算口径

只在原目录运行，使用已有 τ-bench 依赖。原始数据留在服务器。下列命令仅重算已结束的开发面板和公开合成条件。

```bash
cd ~/agent/agent-research
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m dav.intent_probe
.venv/bin/python -B -m dav.intent_audit ic31
```

复用 suffix_report 对用户清单、调用种子、树内共享、无磁盘缓存、预算、重放和首次分歧的核验。主臂为每批最后一臂。正式披露按历史位置恢复完整提案和依据，核实消息正文、版本与相邻明确同意。票据、执行载荷和步骤对应才算 ticket_ok。此项复用了同一授权函数，可检出记录错位及载荷篡改，不能排除共用规则错误。停止后的 yes 不计许可。计分由官方终局给出，另以参考写入多重集诊断候选及已接受操作。候选覆盖按同一位置同载荷去重，不说明存在一条始终合法的完整计划。

scope_ask 是控制器选择，ask_sent 为已实际派发，ask_stop 为紧邻模拟客户发出终止标记。disclose 与 redisclose 的次数分别统计首提案和原许可失效后的新披露。invalidated 表示未通过紧邻确认规则，其中包含没有明确回应的情况。changed_method、changed_goods、changed_amount 基于票据依赖差异，不能都解释为客户改变了主意。renewed_write 为再次披露后通过批准并实际派发，是否无显式工具错误另计。相同用户可多次出现。除实际对照，所有确认词检查均不代表语义安全盲审。

复核结果中的每个 all 都是 single 与 multi 之和。额外调用只计旧执行器的提案和裁决，普通执行器及客户调用均计入总时长和真实调用。分支配对不能排除续跑波动。每人在两个独立续跑和原策略之间，只计一次是否出现差异。
