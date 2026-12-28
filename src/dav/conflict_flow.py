"""独立检查候选池、追问与重授权路径。只重算历史，无工具提交。"""
from collections import Counter
from pathlib import Path
import json
import sys

from .conflict_choice import question, select
from .conflict_profile import matched
from .conflict_sample import study
from .intent_scope import diff, ticket, valid
from .intent_replay import challenge
from .op_policy import WRITES
from .suffix_audit import observations, require
from .tx_audit import replay
from .tx_policy import key
from .live_env import load


def verify(e, ref):
    h, cand, _, attempts = observations(e)
    tr = e["trace"]
    result, stress = Counter(), Counter()
    last = None
    for ev in tr:
        if ev["kind"] in ("redeem","invalidated"):
            i = ev["index"]
            require(last and last["index"]+2 == i and i<=len(h))
            require(valid(h[:i],last) == (ev["kind"]=="redeem"))
            if ev["kind"] == "redeem":
                last = None
        if ev["kind"] not in ("disclose","redisclose","conflict","panel"):
            continue
        i = ev["index"]
        if ev["kind"] == "panel":
            g = list(ev["ground"])
            result["second_write"] += int(bool(ev["second"]))
            result["second_in_pool"] += int(bool(ev["second"]) and ev["second"] in ev["pool"])
            result["enum_point"] += int(bool(g))
            result["enum_size"] += len(g)
            result["empty_pool"] += int(not ev["pool"])
            result["singleton"] += int(len(ev["pool"])==1)
            result["multiple"] += int(len(ev["pool"])>1)
            result["new_chosen"] += int(ev["chosen"] is not None and ev["chosen"] != ev["primary"])
            if ref in set(map(key,ev["pool"])) and key(ev["primary"]) != ref:
                result["added"] += 1
                result["added_chosen"] += int(key(ev["chosen"])==ref)
            continue
        if i == len(h):
            require(e["reason"]=="timeout")
            continue
        if ev["kind"] == "conflict":
            p, = [a for a in tr if a["kind"]=="panel" and a["index"]==i]
            q = question(h[:i],p["pool"],matched)
            require(q and q["ask"]==h[i][1] and q["field"]==ev["field"])
            require(not any(j==i+2 for j,_,_ in attempts))
            result["choice_rebuilt"] += 1
            # Artificial option replies verify draft isolation, not real customer behavior.
            for j,c in enumerate(q["choices"],1):
                answer = "Option "+str(j)
                b = select(q,answer)
                stress["options"] += 1
                if not b:
                    stress["ambiguous"] += 1
                    continue
                require(b==c["action"])
                branch = h[:i]+[("agent",q["ask"]),("customer",answer)]
                t = ticket(branch,b,"brief")
                require(t and not valid(branch,t))
                require(valid(branch+[("agent",t["ask"]),("customer","Yes.")],t))
                stress["option_fresh_only"] += 1
            continue
        b, = [a for j,source,a in cand if j==i and source=="plan"]
        t = ticket(h[:i],b,ev.get("form","full"))
        require(t and t["ask"]==h[i][1] and t["scope"]==ev["version"])
        stress.update(challenge(h[:i],t))
        if ev["kind"]=="redisclose":
            require(last and diff(last,t) == ev["changed"] and not valid(h[:i],last))
            result["renewals_checked"] += 1
            result["old_exact"] += int(key(last["action"])==ref)
            result["new_exact"] += int(key(b)==ref)
            result["wrong_to_exact"] += int(key(last["action"])!=ref and key(b)==ref)
            if (i+2,key(b),"accepted") in attempts:
                require(valid(h[:i+2],t) and not valid(h[:i+2],last))
                result["fresh_accepted"] += 1
                result["fixed_and_won"] += int(e["y"] and key(last["action"])!=ref and key(b)==ref)
        last = t
    return result,stress


def main(name):
    root = Path("results/external_tau_59a200c")
    rows, arms, info = replay(Path("results/dav_live_"+name),"dev",study(root,name))
    cat = load(root)["retail/train"]
    counts, edits = Counter(), Counter()
    for row in rows:
        target, = [key(dict(name=a.name,kwargs=a.kwargs))
                   for a in cat[row["index"]].actions if a.name in WRITES]
        r,s = verify(row["arms"][arms[-1]],target)
        counts.update(r)
        edits.update(s)
    print(json.dumps(dict(ledger=info,observed=counts,artificial=edits),sort_keys=True))


if __name__=="__main__":
    main(sys.argv[1])
