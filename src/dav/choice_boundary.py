"""只读诊断。还原已发生的决策，不向模型、用户或环境发出新动作。"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
import json
from unittest.mock import patch

from .choice_audit import provider, reference
from .choice_policy import Policy
from .choice_value import choose
from .intent_chain import trajectory
from .suffix_audit import require
from .tx_audit import replay


def action(d):
    return d["action"], d["index_q"]


def sensitivity(e, fresh=False):
    """在 策略真实到达的公开前缀上依次重播。首动作或估值不同立即中止。"""
    h=[tuple(v) for v in e["hist"]]
    events={x["index"]:x for x in e["trace"] if x["kind"]=="decision44"}
    tally=Counter()
    if not events:
        return tally
    if fresh:
        from .choice_context import Context
        from .choice_frontier import decide
        if fresh=="proof46":
            from .choice_propose import Proposal
            p=Proposal("v46", [], "", None)
        else:
            p=Context("v45", [], "", None)
        fn,hook=decide,"dav.choice_context.decide"
    else:
        p=Policy("v44", [], "", None)
        fn,hook=choose,"dav.choice_policy.choose"
    p.audit_candidates=True
    p.limit=e["limit"]
    def visit(n,queries,slots,seconds,**kw):
        result=fn(n,queries,slots,seconds,**kw)
        original=events[i]
        require(all(original[k]==v for k,v in result.items()))
        require(original["n"]==n and slots==original["slots"])
        tally["reproduced"]+=1
        tests=dict(no_repair=dict(renew_weight=0.),full_repair=dict(renew_weight=1.),
                   no_pressure=dict(pressure=False))
        if fresh:
            tests.update(no_retry=dict(retry=False),neither=dict(retry=False,renew_weight=0.),
                         no_verbose=dict(verbose=False),fixed=dict(fixed=True))
            tally["ample_flip"]+=int(result["altered"])
        else:
            tests.update(empirical=dict(contamination=0.),worst=dict(contamination=1.),
                         ample=dict(regime="blind44"))
        for key,override in tests.items():
            alternate=fn(n,queries,slots,seconds,**{**kw,**override})
            if alternate["values"]!=result["values"]:
                tally[key+"_values"]+=1
            if action(alternate)!=action(result):
                tally[key+"_flip"]+=1
                tally[key+"_"+alternate["action"]+"_to_"+result["action"]]+=1
        return result
    # 用原决策的精确秒数重建状态。前置读取不依赖秒数，逐步核对前缀。
    with patch(hook,visit):
        for i in range(1,max(events)+1,2):
            t=events.get(i,{}).get("seconds",20.)
            msg=p.run(h[:i],lambda: t)
            if i < len(h):
                require(("agent",msg)==h[i])
            else:
                require(e["reason"]=="timeout")
    require(tally["reproduced"]==len(events))
    return tally


def first(a,b):
    """实际动作首次不同时分组。已出现的时间和状态匹配另由主审计验证。"""
    h,k=a["hist"],b["hist"]
    idx=next((i for i,(x,y) in enumerate(zip(h,k)) if x!=y),None)
    if idx is None:
        return "identical" if h==k else "length"
    def at(e):
        return next((x["action"] for x in e["trace"] if x["kind"]=="decision44"
                    and x["index"]==idx),e["hist"][idx][0])
    return at(b)+"_to_"+at(a)


def report(name):
    root=Path("results/external_tau_59a200c")
    dataset=provider(name)
    rows,arms,ledger=replay(Path("results/dav_live_"+name),"dev",dataset.study(root,name))
    tally,users=Counter(),Counter()
    fresh=name if name in ("fresh45","proof46") else False
    controls=("fixed45","once45","freeze45","v44") if fresh else ("fixed44","blind44","freeze44","v43")
    target="v45" if fresh else "v44"
    if fresh=="proof46":
        controls=("fixed46","short46","freeze46","v45","v44")
        target="v46"
    contrasts={a:defaultdict(Counter) for a in controls}
    for row,task in zip(rows,dataset.tasks(root),strict=True):
        e=row["arms"][target]
        c=sensitivity(e,fresh)
        tally.update(c)
        users.update({k:1 for k,v in c.items() if v})
        ref=[reference(task)]
        y=trajectory(e,ref)["strict"]
        for name,groups in contrasts.items():
            other=row["arms"][name]
            contrast=first(e,other)
            z=trajectory(other,ref)["strict"]
            require(contrast!="identical" or y==z)
            groups[contrast].update(n=1,win=int(y>z),loss=int(y<z),tie=int(y==z))
    return dict(ledger=ledger,events=tally,customers=users,compared=contrasts)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("name",choices=["choice44","extra44","fresh45","proof46"])
    print(json.dumps(report(parser.parse_args().name),sort_keys=True))
