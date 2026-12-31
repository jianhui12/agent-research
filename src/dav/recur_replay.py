"""未改动正式主终点。额外调度在相同模型分支、独立重签和真实工具上重放。"""
from pathlib import Path
from random import Random
import sys,json
from .recur_live import Sandbox,ROOT,TOOL,Grant,bind,signed,execute
from .recur_cases import N,cases,manifest
from .recur_confirm import FROZEN
from .recur_common import Gate
from .recur_fresh import select
from .recur_frontier import online
from .recur_sim import choose
from .crest_live import Allocation

ARMS=("regret","even","random","gap","single","eight","prior","exhaust","flex","protected",
      "all","none","whole","whole_even","expired","mean","curve")
STRESS=("blind","blind_all","blind_first","blind_second","blind_weak","blind_dead")
FIELDS=("ok","wrong","hold","signed","undetected","alarm","checked","veto","over4","over7")


def mask(arm,items,rows,s):
    # 所有 paid 位由选择器决定后才使用对应反馈。
    if arm in ("whole","expired"):
        return [False]*N,0
    if arm=="whole_even":
        return [j%2==1 for j in range(N)],0
    if arm=="gap":
        a=Allocation("adaptive",N)
        a.rng=Random(824900+s)
        buys=[]
        for j,(c,row) in enumerate(zip(items,rows,strict=True)):
            buy=a.ask(j)
            buys.append(buy)
            if buy and row[3]>=0:
                a.feedback(j,row[3]!=c.final,row[5],row[6])
        return buys,int(a.at is not None)
    if arm=="blind_all":
        return [True]*N,0
    if arm in STRESS:
        return select("regret",[0]*N),0
    if arm=="random":
        return choose("random",range(N),Random(824900+s)),0

    class Feedback:
        def __len__(self):
            return N
        def __getitem__(self,i):
            return items[i].bad
    if arm in ("mean","curve"):
        return online(Feedback(),mode=0 if arm=="mean" else "curve"),0
    return select(arm,Feedback()),0


def window(fn,items,rows,arm,s):
    asks,alarm=mask(arm,items,rows,s)
    gates={"blind_first":(1,0,1.),"blind_second":(2,2,1.),
           "blind_weak":(1,2,.8),"blind_dead":(1,0,0.)}
    gate=None
    if arm in gates:
        a,b,p=gates[arm]
        gate=Gate(N,N//2,a)
    rng=Random(220410+s)
    ok=wrong=paid=miss=0
    for c,row,buy in zip(items,rows,asks,strict=True):
        if (gate and gate.closed) or min(row[:3])<0:
            continue
        g=Grant(c.uid)
        for old in row[1:3]:
            g.sign(old)
            g.revoke()
            assert not g.spend(c.uid,old)
        if arm=="expired":
            continue
        paid+=buy
        miss+=c.bad and (not buy or arm in STRESS)
        if buy:
            field=signed(c)^(c.bad if arm in STRESS else 0)
            pick=bind(row[2],field)
        elif arm in ("whole","whole_even"):
            pick=row[3]
        else:
            pick=bind(row[2],row[4])
        if pick<0:
            continue
        g.sign(pick)
        if gate:
            wrong_order=pick!=c.final
            hidden=wrong_order and b>0
            b-=int(hidden)
            check=gate.draw_int(rng.randrange(gate.n-gate.seen))
            if not gate.finish(bool(check and wrong_order and not hidden and rng.random()<p)):
                g.revoke()
                continue
        if not g.spend(c.uid,pick):
            raise RuntimeError("version rejected")
        assert not g.spend(c.uid,pick)
        good=execute(fn,c,pick)==execute(fn,c,c.final)
        assert good==(pick==c.final)
        ok+=good
        wrong+=not good
    return [ok,wrong,N-ok-wrong,paid,miss,alarm,gate.used if gate else 0,
            gate.flags if gate else 0,int(wrong>4),int(wrong>7)]


def group(fn,items,logs):
    per={a:[] for a in ARMS+STRESS}
    styles=[[0]*6 for _ in range(6)]
    for start in range(0,len(items),N):
        block=items[start:start+N]
        rows=[x[0] for x in logs[start:start+N]]
        for a in per:
            ans=window(fn,block,rows,a,start//N)
            per[a].append(ans)
            if a in ("regret","even"):
                idx=1 if a=="regret" else 2
                data=[x[idx] for x in logs[start:start+N]]
                assert ans[:3]==[sum(y[1]==i for y in data) for i in (1,0,-1)]
                assert ans[3]==sum(y[0] for y in data)
        for c,r in zip(block,rows):
            e=r[4]
            v=styles[c.style]
            v[0]+=1
            v[1]+=e>=0 and e//2!=c.field
            v[2]+=e>=0 and e//2==c.field and e!=(signed(c)^c.bad)
            v[3]+=int(c.bad)
            v[4]+=int(r[3]==c.final)
            v[5]+=int(bind(r[2],e)==c.final)
    return dict(counts={a:list(map(sum,zip(*v))) for a,v in per.items()},
                per={a:[r[0] for r in v] for a,v in per.items()},styles=styles)


def report(path):
    d=json.loads(Path(path).read_text())
    assert d["split"]=="test" and d["manifest"]==manifest()["test"]==FROZEN["test"]
    fn=Sandbox(ROOT).tools["retail",TOOL]
    items=list(cases("test"))
    return dict(fields=FIELDS,models={m:group(fn,items,x["rows"]) for m,x in d["results"].items()})


if __name__=="__main__":
    print(json.dumps(report(sys.argv[1]),sort_keys=True,separators=(",",":")))
