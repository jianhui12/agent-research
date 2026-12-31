"""停写后的归因。预留额度从主控制器先扣除，未用不返还。"""
from concurrent.futures import ProcessPoolExecutor
from random import Random
from .crest_run import run,FIELDS,ADDED,emit
from .crest_watch import Gap

SCENES=("late","return","corrupt","stable")
CAPS=(0,24,48,96)
N=24576
# 新用户流，固定同一到访顺序和故障带，独立比较最近与全历史。
SEEDS=tuple(range(733000,733064))


class Trace:
    def __init__(self,cap,seed):
        self.cap=cap
        self.stats=None
        self.seed=seed

    def trigger(self,free,labels):
        if self.stats is not None: return
        self.stats=[]
        # 只读未查成交序号。不以错误位、内部报告或模型信心选取。
        ids=[(idx,x) for idx,_,x in free if idx>=0]
        for recent in (True,False):
            positions=list(ids)
            if recent: positions.sort(key=lambda p:-p[0])
            else: Random("crest121/"+str(self.seed)).shuffle(positions)
            diag=Gap()
            used=errors=0
            for tick,bad in positions[:self.cap]:
                z=labels(tick,bad)
                used+=1
                errors+=int(z[0])
                if diag.add(*z): break
            self.stats.append([int(diag.hit),used,errors])


def process(args):
    s,z,cap=args
    audit=Trace(cap,z)
    quota=512-5*cap//4
    row=run((s,z,N,quota,"surge",5),diagnostic=audit)
    r=dict(zip(FIELDS+ADDED,row,strict=True))
    hit=int(audit.stats is not None)
    a,b=audit.stats if hit else ([0]*3,[0]*3)
    assert r["used"]+5*max(a[1],b[1])<=2048
    return [r["success"],r["wrong"],r["used"],r["dangerous"],r["gap_alarm"],
            hit,*a,*b,r["wrong_after"]]


def trial():
    jobs=[(s,z,k) for s in SCENES for k in CAPS for z in SEEDS]
    rows={}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for (s,_,k),r in zip(jobs,ex.map(process,jobs),strict=True):
            rows.setdefault(s+"/"+str(k),[]).append(r)
    return dict(n=N,seeds=SEEDS,paired=rows,fields=["success","wrong","used","dangerous","gap",
              "trigger","recent","nrecent","xrecent","random","nrandom","xrandom","after"])


if __name__=="__main__":
    emit(trial())
