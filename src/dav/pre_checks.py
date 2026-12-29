"""事后检查基线中目标命中与写入前的相邻肯定。只读，不改变评分。"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from .intent_chain import trajectory
from .link_audit import reference, differences
from .op_policy import WRITES, approval, assent
from .pre_diagnosis import row_stats
from .pre_study import study, revision
from . import pre_panel, pre_revision, pre_next
from .tx_audit import replay
from .tx_sample import SEED


def adjacent(h,i):
    if i<2 or h[i-1][0]!="customer" or h[i-2][0]!="agent" or h[i-2][1]["name"]!="respond":
        return False
    s=h[i-1][1]
    return bool("###STOP###" not in s and (approval(s) or assent(s)))


def inspect(e,ref):
    h=e["hist"]
    attempts=[i for i,(role,a) in enumerate(h) if role=="agent" and a["name"] in WRITES]
    accepted=[i for i in attempts if i+1<len(h) and h[i+1][0]=="tool"
              and not h[i+1][1].lower().startswith("error")]
    strict=trajectory(e,[ref])["strict"]
    aligned=sum(adjacent(h,i) for i in accepted)
    return Counter(n=1,attempts=len(attempts),accepted=len(accepted),strict=strict,
                   immediate=aligned,strict_with_adjacent=int(strict and bool(accepted) and aligned==len(accepted)),
                   repeated_pause=sum(x["kind"]=="pause" for x in e["trace"]))


def collect(name,provider,sampler):
    root=Path("results/external_tau_59a200c")
    rows,arms,ledger=replay(Path("results/dav_live_"+name),"dev",sampler(root,name))
    cat={"retail/"+name:provider.tasks(root)}
    out={a:Counter() for a in arms if not a.startswith("clone_")}
    for r in rows:
        ref=reference(cat,r)
        for a in out:
            out[a].update(inspect(r["arms"][a],ref))
    return dict(ledger=ledger,arms=out)


def follow():
    root=Path("results/external_tau_59a200c")
    rr,a,ledger=replay(Path('results/dav_live_pre42'),'dev',pre_next.study(root,'pre42'))
    assert a==pre_next.ARMS and len(rr)==16
    cat={'retail/pre42':pre_next.tasks(root)}
    stats=defaultdict(lambda: defaultdict(Counter))
    y=defaultdict(list)
    for row in rr:
        ref=reference(cat,row)
        for arm in ['v41','bind42','v42']:
            e=row['arms'][arm]
            c=row_stats(e,ref)
            for kind in ['prefer_order_id','scope_rebuild']:
                c[kind]=int(any(m['kind']==kind for m in e['trace']))
            for label in ['all',ref['name'].split('_')[0],'two' if len(ref['kwargs'].get('item_ids',[]))>1 else 'other']:
                stats[label][arm].update(c)
            y[arm].append(c['strict'])
    w=np.random.default_rng(SEED).multinomial(16,np.full(16,1/16),size=5000)/16
    return dict(ledger=ledger,funnel=stats,bind_vs_41=differences(y["bind42"],y["v41"],w))


if __name__=="__main__":
    z={name:collect(name,provider,sampler) for name,provider,sampler in (
        ("pre41",pre_panel,study), ("rev41",pre_revision,revision), ("pre42",pre_next,pre_next.study))}
    z["stages"]=follow()
    print(json.dumps(z,sort_keys=True,allow_nan=False))
