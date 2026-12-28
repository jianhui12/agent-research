"""从已完成面板重建工具效果。禁止重新调用客户或模型。"""
from collections import Counter
from pathlib import Path
import json
import sys

from .intent_single import study
from .intent_scope import ticket, valid
from .intent_policy import revision
from .op_policy import account
from .live_env import load
from .suffix_audit import require
from .tx_audit import replay


# 与 analysis/dav_tx_witness.py 的冻结口径一致，比较组从参数传入。
def score_replay(rows,cat,arms):
    """Offline reconstruction of agent effects. No new user turns or model access."""
    from dav.live_env import environment
    from tau_bench.types import Action
    from tau_bench.envs.base import RESPOND_ACTION_NAME
    def unavailable(*args):
        raise AssertionError("offline")
    out={}
    for arm in arms:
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


def challenge(h, t):
    """人为改写答复，不是已观测的客户行为。只在已有账户中找不同支付方式。"""
    def answer(text):
        return h + [("agent", t["ask"]), ("customer", text)]
    c = Counter(proposals=1, accepted_yes=int(valid(answer("Yes."), t)))
    for label, s in (("withdraw", "No, please stop."),
                     ("stop", "Yes. ###STOP###"),
                     ("qualified", "Yes, but change my payment method.")):
        c["accepted_"+label] = int(valid(answer(s), t))
    old = t["action"]["kwargs"].get("payment_method_id")
    if not old:
        return c
    for method in sorted(account(h).get("payment_methods", {})):
        if method == old:
            continue
        revised = answer("Yes, but use "+method+" instead.")
        expected = dict(t["action"], kwargs=dict(t["action"]["kwargs"], payment_method_id=method))
        fresh = ticket(revised, expected, t.get("form","full"))
        if not fresh:
            continue
        c["alternative"] = 1
        c["old_accepted"] = int(valid(revised, t))
        c["patch_ok"] = int(revision(revised, t) == expected)
        c["new_accepted_early"] = int(valid(revised, fresh))
        confirmed = revised + [("agent", fresh["ask"]), ("customer", "Yes.")]
        c["fresh_approved"] = int(valid(confirmed, fresh))
        break
    return c


def main(name):
    require(__debug__ and name in ("ic31","ic32","ic33"))
    root = Path("results/external_tau_59a200c")
    p = Path("results/dav_live_"+name)
    rows, arms, info = replay(p, "dev", study(root, name))
    cat = load(root)["retail/train"]
    out = score_replay(rows, cat, [k for k in arms if "_" not in k])
    counter = Counter()
    for row in rows:
        e = row["arms"][arms[-1]]
        h = [tuple(x) for x in e["hist"]]
        plans = {x["index"]: x["action"] for x in e["trace"]
                 if x["kind"] == "candidate" and x["source"] == "plan"}
        for ev in e["trace"]:
            if ev["kind"] not in ("disclose","redisclose") or ev["index"] >= len(h):
                continue
            i = ev["index"]
            t = ticket(h[:i], plans[i], ev.get("form","full"))
            require(t and t["ask"] == h[i][1])
            counter.update(challenge(h[:i], t))
    print(json.dumps(dict(ledger=info, scores=out, synthetic_edits=counter), sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
