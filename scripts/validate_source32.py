"""Validate online budgets and interval inclusion against an existing exact ledger."""
from concurrent.futures import ProcessPoolExecutor
import json,sys
from dav.scenarios import ScenarioConfig,make_scenario
from dav.pair_v0932 import Corrected,EPS,reserve


def verify(row):
    cfg=ScenarioConfig(recovery_mode="derived",recovery_semantics="transactional",
        verification_budget=5,recovery_budget=10,propagation=row["propagation"],
        sensitivity=row["accuracy"],specificity=row["accuracy"])
    s,c=make_scenario(row["top"],cfg,graph_seed=row["graph"])
    for v,y in row["obs"]:
        s.record_verification(v,y)
    d={"grid":row["grid"],"top":row["top"]}
    limit=32*len(s.graph.logical_nodes)
    for mode in ("step","cert"):
        m=Corrected(c,limit,mode)
        m.decide(s)
        z=m.log[0]
        assert z["conflict"] and z["proposal"][1]==row["j"] and z["original"][1]==row["k"]
        assert abs(z["local"]-row["local"][0])<1e-7
        assert m.used+reserve(s)<=limit
        d[mode]=dict(retain=z["retain"],abstain=z["abstain"],extra=z["extra"])
        if mode=="step" and not z["abstain"]:
            assert abs(z["backup"]-row["backup"])<1e-7
        if mode=="cert":
            gl,gu,fl,fu=z["bounds"]
            g,f,_=row["full"]
            assert gl-EPS<=g<=gu+EPS and fl-EPS<=f<=fu+EPS
            if z["retain"]:
                assert g<0 and f>0
            d[mode]["bounds"]=z["bounds"]
    return d


if __name__=="__main__":
    with open(sys.argv[1]) as source,ProcessPoolExecutor(8) as pool:
        for x in pool.map(verify,map(json.loads,source)):
            print(json.dumps(x),flush=True)
