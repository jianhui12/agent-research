# DAV v0.11.41–43 复算与版本记录

[实验结论](DAV_pre_results.md) · [主预登记](DAV_pre_protocol.md) · [补充预登记](DAV_pre_stress.md) · [样本构造](DAV_pre_panel.md) · [改口任务](DAV_pre_revision.md)

研究分支 research/dav-live-v0.11.41、research/dav-live-v0.11.42 和 research/dav-live-v0.11.43。GitHub 为唯一开发源，407-server 在原仓库核对分支、工作树和远端 SHA 后快进。主试验直接从 GitHub 拉取。其后服务器直连 GitHub 出现 TLS 中断和超时，取消了阻塞的第二次网络重试，改由本机从 GitHub 只取对应分支的增量对象，再将 Git bundle 传至原仓库的 results。核对包的 SHA-256 和前置提交，在原仓库用 git bundle verify 及 git fetch 导入同一提交，核对 GitHub 分支、跟踪分支和服务器 HEAD。没有在服务器另建工作树或改源文件。历史输出及逐轮客户对话只保留在服务器。下列版本均为 GitHub 提交。

|步骤|提交|说明|
|---|---|---|
|起点|[f8febc9](https://github.com/jianhui12/agent-research/commit/f8febc91a27e526f8c3b015cfbadbc3b4d17f512)|v40 归档|
|主预登记|[95a98ec](https://github.com/jianhui12/agent-research/commit/95a98ecde082a8726a02c2f714bf05558572f3da)|先定对照与终点|
|独立任务|[58d008a](https://github.com/jianhui12/agent-research/commit/58d008a5ac5170e7694d8cfc235cee5d7b627acb)|任务生成与原工具可行性，4 项通过|
|主实验|[7fbd79a](https://github.com/jianhui12/agent-research/commit/7fbd79ad2150efb3543fcf3a79e3c6433347e601)|冻结 pre41，383 项相关测试通过|
|补充预登记|[5c4f8bf](https://github.com/jianhui12/agent-research/commit/5c4f8bf94a27ee61aa0c861fbc960e403852d56e)|主试验运行中只查看运行进度，未读主试验成绩|
|补充接口|[bfd0093](https://github.com/jianhui12/agent-research/commit/bfd0093e3a46689d747520028d568a88798c9096)|改口前后目标及重授权整链复核|
|v42 预登记|[9081532](https://github.com/jianhui12/agent-research/commit/908153293379a2ecb3e4af582eb98b682aa7e5a8)|已知 pre41 失败样例，未使用 rev41 成绩|
|v42 执行|[b79f16f](https://github.com/jianhui12/agent-research/commit/b79f16f9230b63a58891c9e3aeb4805c4734af3b)|固定 pre42，410 项相关测试通过|
|只读诊断|[1823bad](https://github.com/jianhui12/agent-research/commit/1823bad259520ee6f6e87166d77579bc7fa1b149)|统一复算键类型，加入相邻肯定检查|
|v43 预登记|[86430e9](https://github.com/jianhui12/agent-research/commit/86430e9d99004f247a249e763337561c96ac5f02)|在 v42 完成后确定动作识别规则|
|v43 执行|[430862a](https://github.com/jianhui12/agent-research/commit/430862acc9a167d555697ad53e95f3418984dda3)|冻结 pre43，388 项相关测试通过|

## 固定环境

原环境 results/external_tau_59a200c，模型目录 results/dav_tau_models_162，镜像 sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd。使用设备 1，qwen3:8b、mistral:7b、gemma2:9b、phi4-mini:3.8b 按摘要检查本地驻留。没有联网调用模型。温度 0，执行种子 11207。四组客户按生成器次序，客户内策略次序随机置换。同一前缀共享模型回答和时间，不跨用户共享。每臂重建环境，不使用磁盘回答缓存。四组都复用 lk40 冒烟用户做一次不计分检查。

```text
pre41 --phase dev --n 24 --arms plain v40 joint41 confirm41 freeze41 clone_v41 v41
rev41 --phase dev --n 12 --arms plain v40 freeze41 clone_v41 v41
pre42 --phase dev --n 16 --arms plain v41 bind42 clone_v42 v42
pre43 --phase dev --n 16 --arms plain v42 clone_v43 v43
```

入口 dav.tx_trial --intent，phase=dev 在此表示研究驱动器的非官方任务阶段，实际 split 分别为 pre41、rev41、pre42 和 pre43。精确命令与 PID 见服务器 results/dav_live_ 加组名的 .job 文件。原始面板和日志不得覆盖。数据摘要覆盖客户指令和参考对象，轨迹摘要覆盖逐轮记录。两种摘要用途不同。

## 台账与校验

|组别|作业 PID|人数 × 策略|计分秒|推理池 GPU 秒|真实调用 / 共享回复|
|---|---:|---:|---:|---:|---:|
|pre41|1601604|24 × 7|454.055|637.453|721 / 658|
|rev41|1656402|12 × 5|185.090|365.758|282 / 165|
|pre42|1686081|16 × 5|264.393|483.487|431 / 255|
|pre43|1722266|16 × 4|226.162|406.257|376 / 193|

四批共 1810 次实际调用，1271 次树内复用，合计 0.526 GPU 小时，含预热、冒烟与分组检查。四批推理池均已关闭。异常日志均为零行，工具拒绝另计。68 个账户的克隆在相同前缀下对话与结果完全相同。实际交集按清单账户重新核对，四批互斥，旧冒烟账户不在其中。相关测试按批次为 383、392、410、388 项，覆盖范围不同，不能相加。

|组别|任务与参考的 SHA-256|panel.jsonl 的 SHA-256|
|---|---|---|
|pre41|`51f6ce006b9dd0609c8d5544d3f2495c110d3b809e2fbd8bc0034945c4581480`|`c3e2a28a62d276f9c3e360ff289d82e40bf16f229f3dc7751ccce9a2c662bc69`|
|rev41|`b0a6b338a39af6bea35a42c278ff38697b400b736184b6249ab6859728cf7bd4`|`80f74cfebd12e0a7d2e9364f8b78a3e3bb218cda0bb3e3ac4aa05ee52a1bca79`|
|pre42|`deebde72a44d7a70534406fe27eb010f0c127ca1ad8efe810a5b046a9be501ae`|`b3ec34e9dba2ecc7f7ca6b73252a7e70854ff649d0e72300e2a65ac44215b3d1`|
|pre43|`7684f2dc810cee16da34c00e67d6b7c2c18001b7b7a7dfd2891b6d5d4619f8f0`|`90047fb686bf8605c8437cac576f418ff6cad7555617f1cfc94b2066d2d687b1`|

pre41 在 7fbd79a 运行，由 bfd0093 复核。rev41 在 bfd0093 运行，由 b79f16f 重放，1823bad 修正仅用于改口链复算的 JSON 键类型。pre42 在 b79f16f 运行，由 1823bad 重放。pre43 在 430862a 运行并重放。图件使用聚合数据在本机由 Python 导出，原始交易与评分只在服务器运行。

全量回归在 v42 通过 1,534 项，用时 249.98 秒。v43 的执行提交 430862a 通过 1,547 项，用时 267.40 秒。后续归档只增补报告、汇总数据与制图材料。

## 原始面板的离线复算

只在原仓库已核对版本并有历史输出时运行。不会再向客户模型发出请求。以下测试与复核均采用服务器现有虚拟环境。

```bash
set -eu
cd ~/agent/agent-research
git status -sb
test "$(git branch --show-current)" = research/dav-live-v0.11.43
git diff --quiet
git diff --cached --quiet
exec 9>results/.dav_iterations.lock
flock -n 9
git fetch origin research/dav-live-v0.11.43
git merge --ff-only origin/research/dav-live-v0.11.43
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/research/dav-live-v0.11.43)"
export PYTHONPATH="$PWD/results/dav_live_deps_110:$PWD/src" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m pytest -q
.venv/bin/python -B -m dav.pre_panel
.venv/bin/python -B -m dav.pre_revision
.venv/bin/python -B -m dav.pre_next
.venv/bin/python -B -m dav.pre_final
for name in pre41 rev41 pre42 pre43
do
  sha256sum "results/dav_live_$name/panel.jsonl"
  .venv/bin/python -B -m dav.link_audit "$name"
done
.venv/bin/python -B -m dav.pre_diagnosis
.venv/bin/python -B -m dav.pre_changes
.venv/bin/python -B -m dav.pre_checks
.venv/bin/python -B - <<'PY'
from dav.link_control import report, retail_tools
import json
print(json.dumps(report(retail_tools(),('v39','v40','joint41','confirm41','freeze41','v41')),sort_keys=True))
print(json.dumps(report(retail_tools(),('v39','v41','bind42','v42')),sort_keys=True))
print(json.dumps(report(retail_tools(),('v39','v42','v43')),sort_keys=True))
PY
```

[主试验聚合](pre/pre41.json) · [阶段分解](pre/diagnosis.json) · [补充试验聚合](pre/rev41.json) · [改口链](pre/changes.json) · [脚本客户](pre/controlled.json) · [后续验证](pre/pre42.json) · [过程检查](pre/checks.json) · [v42 脚本复算](pre/ctrl42.json)

[v43 核验](pre/pre43.json) · [动作解析复算](pre/verb.json) · [v43 脚本复算](pre/ctrl43.json)

metrics 为原版评分器结果、严格完成、分层和配对。replay 复算每个非克隆策略的原工具写入、数据库与文本目标、空操作和实际结束原因。flow 按披露或提交事件计，阶段分解和改口链按客户去重。没有触发的计数在部分 Counters 中省略。克隆不作为独立样本。未触发的机制不据同分推断等效。

### 新增批准与同前缀复核

下述只读复核使用存量面板，检查新识别的肯定在两臂中具有同样的真实历史、方案和版本。若出现早于许可分歧的其他对话差异，另行记录，禁止归为解析带来的改善。

```bash
.venv/bin/python -B - <<'PY'
from pathlib import Path
from collections import Counter
from dav.pre_final import study, tasks, ARMS
from dav.pre_checks import inspect
from dav.pre_diagnosis import row_stats
from dav.link_events import _issued
from dav.suffix_audit import observations,require
from dav.tx_policy import key
from dav.tx_audit import replay
from dav.pre_verb import imperative
from dav.intent_scope import valid,ticket
import json
root=Path("results/external_tau_59a200c")
rows,arms,ledger=replay(Path("results/dav_live_pre43"),"dev",study(root,"pre43"))
require(len(rows)==16 and arms==ARMS)
cat=tasks(root)
out={a:Counter() for a in ("plain","v42","v43")}
c=Counter(n=len(rows))
for r in rows:
    w=cat[r["index"]].actions[0]
    ref=dict(name=w.name,kwargs=w.kwargs)
    for arm in out:
        e=r["arms"][arm]
        if arm=="plain":
            out[arm].update(inspect(e,ref))
        else:
            out[arm].update(row_stats(e,ref))
    offers=[]
    for arm in ("v43","v42"):
        h,cand,_,writes=observations(r["arms"][arm])
        offers.append((h,_issued(r["arms"][arm],h,cand),writes))
    (h,a,writes),(s,b,prior)=offers
    changed=False
    for i,x in a.items():
        original=ticket(h[:i],x["t"]["action"],x["t"]["form"].removeprefix("verb_"))
        require(original["ask"]==x["t"]["ask"] and original["scope"]==x["t"]["scope"])
        extra=x["approved"] and not valid(h[:i+2],original)
        matched=(i in b and h[:i+2]==s[:i+2] and x["token"]==b[i]["token"]
                 and x["t"]["scope"]==b[i]["t"]["scope"])
        c["matched"]+=int(matched)
        if not extra:
            continue
        require(imperative(x["text"],x["t"]["action"]["name"]))
        if not changed:
            require(matched and not b[i]["approved"])
        changed=True
        c["new_yes"]+=1
        c["new_yes_exact"]+=int(x["token"]==key(ref))
        c["new_write"]+=sum(j==i+2 and k==x["token"] and state=="accepted" for j,k,state in writes)
    c["new_users"]+=int(changed)
    if changed:
        c["new_strict"]+=inspect(r["arms"]["v43"],ref)["strict"]
    else:
        c["other_difference"]+=int(h!=s)
print(json.dumps(dict(ledger=ledger,stages=out,matched=c),sort_keys=True))
PY
```
