"""当对方说「其余沿用」时，改用可见中稿为主观语义参照的事后敏感性。"""
import json
from .recur_cases import cases
from .recur_cross import read
from .recur_live import signed,bind,execute,Sandbox,ROOT,TOOL

MODES=("frozen","explicit","adopt")
POLICIES=("regret","even","all","none")


def label(c,row,mode):
    if mode not in MODES:
        raise ValueError("label")
    if mode=="frozen" or (mode=="explicit" and c.style not in (0,2)):
        return c.final
    return bind(row[2],signed(c))


def score(fn,items,rows,mode):
    totals={a:0 for a in POLICIES}
    changed=[]
    for i,(c,(row,x,y)) in enumerate(zip(items,rows,strict=True)):
        if min(row[:5])<0:
            raise ValueError("requires complete proposals")
        goal=label(c,row,mode)
        if goal!=c.final:
            changed.append(i+1)
        for a,buy in zip(POLICIES,(x[0],y[0],1,0)):
            code=bind(row[2],signed(c) if buy else row[4])
            totals[a]+=execute(fn,c,code)==execute(fn,c,goal)
    return dict(counts=totals,changed=changed,net=totals["regret"]-totals["even"])


def run():
    fn=Sandbox(ROOT).tools["retail",TOOL]
    raw=read("test126")["results"]
    old=read("replay138")["models"]
    out={}
    for m,d in raw.items():
        report={t:score(fn,cases("test"),d["rows"],t) for t in MODES}
        assert all(report["frozen"]["counts"][k]==old[m]["counts"][k][0] for k in POLICIES)
        out[m]=report
    return out


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
