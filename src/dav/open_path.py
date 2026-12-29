"""已完成面板的开发诊断，不显示客户文本和任何标识。"""
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
import json
import sys
import numpy as np

from .conflict_preference import norm
from .intent_chain import trajectory
from .intent_scope import ticket
from .live_env import load
from .live_run import paired
from .open_sample import study
from .open_space import HALT
from .op_policy import WRITES, lookup, account, records
from .suffix_audit import require, observations
from .tx_audit import replay
from .tx_policy import key
from .tx_sample import SEED


def exact_p(w, l):
    n = w+l
    return min(1., 2*sum(comb(n,i) for i in range(min(w,l)+1))/(2**n))


def closest(actions, ref):
    def diff(a):
        if a["name"] != ref["name"]:
            return ["tool"]
        return sorted(k for k in a["kwargs"].keys() | ref["kwargs"].keys()
                      if a["kwargs"].get(k) != ref["kwargs"].get(k))
    fields = min((diff(a) for a in actions), key=lambda v: (len(v), v), default=None)
    return "none" if fields is None else "+".join(fields) or "exact"


def path(e, ref):
    h, candidates, _, attempts = observations(e)
    pre = h[:next((j for j,_,_ in attempts),len(h))]
    uid, _, orders = lookup(pre)
    oid = ref["kwargs"]["order_id"]
    trace = e["trace"]
    spaces = [x for x in trace if x["kind"]=="space"]
    exact = [a for i,s,a in candidates if s!="attempt" and key(a)==key(ref)]
    disclosed = [x["index"] for x in trace if x["kind"] in ("disclose","redisclose")
                 and x["index"]<len(h) and any(i==x["index"] and s=="plan" and key(a)==key(ref)
                                                for i,s,a in candidates)]
    strict = trajectory(e,[ref])["strict"]
    counter = Counter(n=1, auth=int(bool(uid)), profile=int(bool(account(pre))),
                      correct_read=int(oid in orders), any_space=int(bool(spaces)),
                      ever_pool=int(any(x["choices"] for x in spaces)),
                      possible=int(any(ticket(pre[:i],ref) for i in range(1,len(pre)+1,2))),
                      exact_draft=int(bool(exact)), exact_disclosure=int(bool(disclosed)),
                      exact_accept=int(any(k==key(ref) and s=="accepted" for _,k,s in attempts)),
                      strict=strict)
    if strict:
        label = "strict"
    elif counter["exact_accept"]:
        label = "finish"
    elif disclosed:
        reply = h[disclosed[-1]+1][1] if disclosed[-1]+1<len(h) else ""
        label = "confirm_stop" if "###STOP###" in reply else "confirmation"
    elif exact:
        label = "not_disclosed"
    elif not uid:
        label = "login"
    elif not account(pre):
        label = "account"
    elif oid not in orders:
        label = "order"
    else:
        label = "space_" + str(spaces[-1]["missing"] if spaces else "absent")
    result = {"stage":Counter([label]), "funnel":counter}
    if not strict:
        result["nearest"] = Counter([closest([a for _,_,a in candidates],ref)])
        result["questions"] = Counter(x["field"] for x in trace if x["kind"]=="open_ask")
        result["flags"] = Counter({m[0] for role,t in pre if role=="customer"
                                   for m in HALT.finditer(norm(t))})
        result["end"] = Counter([e["reason"]])
        result["reads"] = Counter(a["name"] for a,_ in records(pre))
    return result


def analyze(name):
    root = Path("results/external_tau_59a200c")
    rows, arms, ledger = replay(Path("results/dav_live_"+name),"dev",study(root,name))
    cat = load(root)["retail/train"]
    main = [a for a in arms if not a.startswith(("clone_", "fresh_"))]
    require(arms[-1] in ("v37","v38"))
    v = arms[-1]
    ys = defaultdict(list)
    stratified = defaultdict(lambda:defaultdict(Counter))
    for row in rows:
        ref, = [dict(name=a.name, kwargs=a.kwargs) for a in cat[row["index"]].actions if a.name in WRITES]
        for a in main:
            ys[a].append(trajectory(row["arms"][a],[ref])["strict"])
        for label,c in path(row["arms"][v],ref).items():
            stratified[ref["name"]][label].update(c)
    n = len(rows)
    weights = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=5000)/n
    pairs = {}
    for a in main[:-1]:
        w,t,l,*ci = paired(ys[v],ys[a],weights)
        pairs[a] = dict(wtl=[w,t,l],delta_pp=ci,p=exact_p(w,l))
    return dict(sha256=ledger["sha256"], strict_pairs=pairs, by_type=stratified)


if __name__ == "__main__":
    print(json.dumps(analyze(sys.argv[1]),allow_nan=False))
