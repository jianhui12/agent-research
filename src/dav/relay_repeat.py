"""仅验证隔离检验的跨期误开概率，不包含交易或不等间隔取样。"""
from concurrent.futures import ProcessPoolExecutor
from random import Random
from .renew_null import interval
from .relay_gate import Unlock
from .relay_run import emit

COUNT = 8000
ARMS = ("v90","reset","loose","wide")
RATES = (.075,.03)
PERIODS, M = 8, 192


def one(args):
    rate, start, reps = args
    tally = [[0,0] for _ in ARMS]
    for s in range(start,start+reps):
        rnd = Random(f"relay99/stress/{s}").random
        found = [False]*len(ARMS)
        for j in range(1, PERIODS+1):
            row=[rnd()<rate for _ in range(M)]
            for i,a in enumerate(ARMS):
                if found[i]:
                    continue
                t = Unlock("loose" if a=="reset" else a,j,M)
                if a=="reset":
                    t.e=t.alpha=.02
                for k,y in enumerate(row):
                    if M-k<t.need():
                        break
                    t.observe(k,y,M-k)
                    if t.open:
                        found[i]=True
                        tally[i][0]+=1
                        tally[i][1]+=int(j==1)
                        break
    return tally


def run():
    jobs=[(p,j*250,250) for p in RATES for j in range(COUNT//250)]
    with ProcessPoolExecutor(max_workers=8) as ex:
        values=list(ex.map(one,jobs))
    d = {}
    for rate in RATES:
        for idx,a in enumerate(ARMS):
            any_open,first = map(sum,zip(*(v[idx] for j,v in zip(jobs,values) if j[0]==rate)))
            d[str(rate)+"/"+a]=dict(first=first,ever=any_open,wilson=interval(any_open,COUNT))
    return dict(reps=COUNT,m=M,periods=PERIODS,results=d)


if __name__=="__main__":
    emit(run())
