"""Post-hoc oracle reachability, risk forecasts and failure modes, never imported by a policy."""
from collections import Counter
from argparse import ArgumentParser
import json
from pathlib import Path

from .tau_replay import load_bank
from .tau_bank import key,alternatives
from .tau_policy import Calibration,apply,observe,make_policy


def reachable(r,roles):
    v,s=r["v"],r["scores"]
    reachable_at=[s[key(v)]["y"]]
    for k in [1,r["k"]]:
        reachable_at.append(max(s[key(u)]["y"] for u in
                                alternatives(v,{a:r["reviews"][a] for a in roles},k)))
    return reachable_at


def audit(rows,cal):
    counts=Counter()
    forecasts={}
    loss=Counter()
    for r in rows:
        v,s=r["v"],r["scores"]
        y=s[key(v)]["y"]
        counts["n"]+=1
        counts["initial"]+=y
        counts["direct"]+=r["archive"]["y"]
        counts["direct_rescue"]+=r["archive"]["y"]>y
        counts["direct_harm"]+=r["archive"]["y"]<y
        counts["archive_mismatch"]+=r["mismatch"]
        counts["ref_errors"]+=len(r["ref_errors"])
        counts["initial_with_refusal"]+=bool(s[key(v)]["errors"])
        p=make_policy(cal,"v158",observe(r))
        counts["conflict"]+=bool(p.group)
        if p.group:
            for j in p.reps:
                u=p.commit(j,r["reviews"]["other"][j]["value"])
            counts["consensus_change"]+=v!=u
            counts["beyond_reps"]+=any(a!=b and i not in p.reps for i,(a,b) in enumerate(zip(u,v)))
            if key(u) in s:
                counts["untimed_benefit"]+=s[key(u)]["y"]>y
                counts["untimed_harm"]+=s[key(u)]["y"]<y
            else:
                counts["uncounted"]+=1
        _,one,two=reachable(r,r["reviews"])
        counts["reachable_1"]+=one
        counts["reachable_K"]+=two
        counts["only_pair"]+=two-one
        for role,ans in r["reviews"].items():
            _,u,w=reachable(r,[role])
            counts[role+"_one"]+=u
            counts[role+"_K"]+=w
            for i,z in enumerate(ans):
                if z["value"] in (None,v[i]):
                    continue
                proposal=apply(v,{i:z["value"]})
                new=s[key(proposal)]["y"]
                g,h=cal.rates(r,i,role,True)
                f=forecasts.setdefault(role,Counter())
                f["n"]+=1
                f["harms"]+=new<y
                f["gains"]+=new>y
                f["predicted_harm"]+=h
                f["predicted_gain"]+=g
                f["brier_harm"]+=(h-int(new<y))**2
                f["brier_gain"]+=(g-int(new>y))**2
        if not y:
            loss["outside" if not two else "pair" if not one else "single"]+=1
    for f in forecasts.values():
        for a in ["brier_gain","brier_harm","predicted_harm","predicted_gain"]:
            f[a]=round(f[a]/f["n"],6)
    return dict(counts=counts,forecasts=forecasts,failures=loss)


def main():
    p=ArgumentParser()
    p.add_argument("bank",type=Path)
    a=p.parse_args()
    rows,h=load_bank(a.bank)
    fit=[r for r in rows if r["phase"]=="cal"]
    dev=[r for r in rows if r["phase"] in ["d1","d2","d3"]]
    c=Calibration(fit)
    print(json.dumps(dict(bank=h,cal=audit(fit,c)["counts"],dev=audit(dev,c))))


if __name__=="__main__":
    main()
