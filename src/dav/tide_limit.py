"""事后反例。在相同客户和故障带上逐一改变反馈机制。"""
from random import Random
from concurrent.futures import ProcessPoolExecutor
from .tide_run import FIELDS,Channel,run_one,emit

N=24576
SCENES=("sound","dark","biased","jump")
ARMS=("mix","pause","serial","slowraw")
SEEDS=tuple(range(577000,577024))


def schedule(scene,seed,n):
    if scene not in SCENES: raise ValueError("stress")
    ch=Channel({"dark":"blind","biased":"hide"}.get(scene,"matched"),seed,n)
    rng=Random(f"tide109/tail/{seed}")
    risk=[0.]*n
    for i in (0,n//2):
        end=i+rng.randint(3200,5300)
        start=i+(rng.randint(1700,1760) if scene=="jump" else 0)
        risk[start:end]=[.30]*(end-start)
    return [0,n//2,n],risk,ch


def execute(job):
    return run_one(job,schedule)


def run():
    jobs=[(s,z,N,512,a,"dialog") for s in SCENES for a in ARMS for z in SEEDS]
    grouped={}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for job,r in zip(jobs,ex.map(execute,jobs),strict=True):
            grouped.setdefault(job[0]+"/"+job[4],[]).append(r)
    return dict(n=N,quota=512,world="dialog",paired=grouped,fields=FIELDS,
                seeds={s:SEEDS for s in SCENES})


if __name__=="__main__":
    emit(run())
