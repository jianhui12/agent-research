"""Read-only, post-freeze diagnostics. No model calls. No customer content exported."""
from collections import Counter
from pathlib import Path
import json
from dav.tx_audit import report,forks
from dav.tx_sample import load,WRITES
from dav.tx_policy import key
from dav.live_agent import compact


def fields(episode,task):
    ref=Counter(key(dict(name=a.name,kwargs=a.kwargs)) for a in task.actions if a.name in WRITES)
    h=episode["hist"]
    seen=Counter()
    count=Counter()
    questions=Counter()
    for i,(t,a) in enumerate(h):
        if t!="agent":
            continue
        if a["name"] in WRITES:
            if i+1<len(h) and h[i+1][0]=="tool" and not h[i+1][1].lower().startswith("error"):
                seen[key(a)]+=1
        if a["name"]!="respond" or i+1==len(h):
            continue
        msg=a["kwargs"]["content"]
        reply=h[i+1][1]
        if msg.startswith("I have not submitted this request yet. Please check the full list:"):
            questions[msg]+=1
            count["confirm"]+=1
            if "###STOP###" in reply:
                count["stops"]+=1
                count["yes_stop"]+=int(reply.lower().strip().startswith("yes"))
    for e in episode["trace"]:
        if "more" in e:
            count["margin"]+=1
            count["future"]+=int(e["more"]>0)
            count["review_flip"]+=int((e["margin"]>0)!=(e["old"]>0))
            count["tail_flip"]+=int((e["margin"]>0)!=(e["short"]>0))
        if e["kind"] in ("inspect_group","skip_group"):
            count["group_decision"]+=1
            count["filtered"]+=int(e["kind"]=="skip_group")
    match=sum((seen & ref).values())
    count.update(dict(any_hit=int(match>0),all_hit=int(match==sum(ref.values())),
                      repeat_confirm=int(max(questions.values(),default=0)>1),
                      partial=int(0<match<sum(ref.values())),unmatched=sum((seen-ref).values()),
                      hit_failed=int(match>0 and not episode["y"]),
                      miss_despite_write=int(bool(seen) and not match),
                      no_write=int(episode["writes"]==0),
                      written_but_failed=int(episode["writes"]>0 and not episode["y"])))
    if sum(ref.values())>1:
        count["multi_total"]+=sum(ref.values())
        count["multi_matched"]+=match
        for action,n in (ref-seen).items():
            count["missing_"+json.loads(action)["name"]]+=n
        count.update(dict(multi_any=int(match>0),multi_all=int(match==sum(ref.values())),
                          multi_partial=int(0<match<sum(ref.values())),multi_writes=sum(seen.values())))
    else:
        count["single_no_write"]+=int(episode["writes"]==0)
    return count


def score_replay(rows,cat,root):
    """Offline reconstruction of agent effects. No new user turns or model access."""
    from dav.live_env import environment
    from tau_bench.types import Action
    from tau_bench.envs.base import RESPOND_ACTION_NAME
    def unavailable(*args):
        raise AssertionError("offline")
    out={}
    for arm in ("v29","plain"):
        counts=Counter()
        for r in rows:
            env=environment(r,unavailable)
            task=cat[r["index"]]
            assert env.task==task
            e=r["arms"][arm]
            for q,a in e["hist"]:
                if q!="agent":
                    continue
                op=Action(**a)
                env.actions.append(op)
                if op.name!=RESPOND_ACTION_NAME and op.name in env.tools_map:
                    try:
                        env.tools_map[op.name].invoke(data=env.data,**op.kwargs)
                    except Exception:
                        counts["tool_exception"]+=1
            # Recompute the benchmark's database and text requirements separately.
            got=env.get_data_hash()
            text=[a.kwargs["content"].lower().replace(",","") for a in env.actions
                  if a.name==RESPOND_ACTION_NAME]
            response_ok=all(any(v.lower() in s for s in text) for v in task.outputs)
            result=env.calculate_reward()
            action_ok=env.get_data_hash()==got
            assert bool(result.reward==1.)==(action_ok and response_ok)
            ended=e["reason"] in ("transfer","stop")
            assert e["y"]==int(ended and action_ok and response_ok and e["s"]<=20.)
            counts["tasks"]+=1
            counts["needs_text"]+=bool(task.outputs)
            counts["db_ok"]+=action_ok
            counts["text_fail"]+=not response_ok
            counts["db_only_failure"]+=int(not action_ok and response_ok)
            counts["db_right_text_wrong"]+=int(action_ok and not response_ok)
            counts["both_wrong"]+=int(not action_ok and not response_ok)
            counts["both_right_unfinished"]+=int(action_ok and response_ok and not ended)
            counts["score"]+=e["y"]
        out[arm]=counts
    return out


def main():
    root=Path("results/external_tau_59a200c")
    cat=load(root)["retail/train"]
    logs={}
    for tag in [f"tx{i}" for i in range(20,30)]+["txH"]:
        q=report(tag)
        logs[tag]=dict(**q["ledger"],usage=q["usage"])
    p=Path("results/dav_live_txH")
    rows=list(map(json.loads,(p/"panel.jsonl").read_text().splitlines()))
    arms=q["manifest"]["arms"]
    cfg=json.loads(Path("docs/tx_freeze.json").read_text())
    assert cfg["arms"]==arms and cfg["n"]==len(rows)==36
    assert not q["usage"]["dev_cache"]
    scores={k:Counter() for k in arms}
    changes={}
    for i,r in enumerate(rows,1):
        task=cat[r["index"]]
        memo={}
        for k in r["order"]:
            e=r["arms"][k]
            for node in e["nodes"]:
                if node[3]:
                    same=(node[3][0],*node[3][2:])
                    assert memo.setdefault(node[1],same)==same
            scores[k].update(fields(e,task))
        a=r["arms"]["v29"]
        for k,b in r["arms"].items():
            if a["y"]!=b["y"]:
                changes.setdefault(k,[]).append([i,b["reason"],b["y"],a["reason"],a["y"]])
    assert forks(rows,"v29","clone_v29")["identical"]==len(rows)
    print(compact(dict(logs=logs,diagnostic=scores,discordant=changes,replay=score_replay(rows,cat,root))))


if __name__=="__main__":
    main()
