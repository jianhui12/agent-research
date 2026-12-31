"""核对全部逐流字段、跨批客户键、预定配对与可重放性。"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from .relay_run import FIELDS,run_one,emit
from . import relay_trial,relay_shift,relay_cost,relay_long

ROOT = Path(__file__).resolve().parents[2]/"docs"/"relay"


def read(stem):
    return json.loads((ROOT/(stem+".json")).read_text(encoding="utf-8"))


def check(d, full):
    assert list(FIELDS)==d["fields"]
    arms = {key.split("/")[1] for key in d["paired"]}
    assert len(d["paired"])==len(d["seeds"])*len(arms)
    for scene,seeds in d["seeds"].items():
        for arm in sorted(arms):
            rows=d["paired"][scene+"/"+arm]
            assert len(rows)==len(seeds)
            for i,(r,seed) in enumerate(zip(rows,seeds)):
                a=dict(zip(FIELDS,r,strict=True))
                assert a["writes"]==a["wrong"]+a["success"]<=d["n"]
                assert a["n"]==d["n"]==a["safe_n"]+a["unsafe_n"]
                assert not a["stale"] and not a["blocked"]
                assert a["used"]+a["wasted"]==d["quota"]
                assert a["used"]>=a["probes"]+a["old"]
                assert a["early"]<=a["opens"]<=a["epochs"]
                if full or i in (0,len(rows)-1):
                    yield (scene,seed,d["n"],d["quota"],arm),r


def verify(full=False):
    keys=set()
    jobs=[]
    count, streams, formal, persons=0,0,0,0
    long=read("long99")
    assert relay_long.paired_cost(long["low"],long["high"])==long["delta"]
    for stem,mod in (("dev94",None),("pilot95",None),("main96",relay_trial),("shift97",relay_shift),
                     ("cost98",relay_cost),("low",relay_long),("high",relay_long)):
        d=long[stem] if stem in ("low","high") else read(stem)
        jobs.extend(check(d,full))
        if mod:
            assert d["ci"]==mod.summarize(d)
        if stem!="high":
            for seeds in d["seeds"].values():
                for seed in seeds:
                    assert seed not in keys
                    keys.add(seed)
                    if mod:
                        persons+=d["n"]
        size=sum(len(rows) for rows in d["paired"].values())
        streams+=size
        count+=size*d["n"]
        if mod:
            formal+=size*d["n"]
    with ProcessPoolExecutor(max_workers=8) as ex:
        for (args,row),actual in zip(jobs,ex.map(run_one,(j[0] for j in jobs))):
            assert actual==row,(args,[(k,x,y) for k,x,y in zip(FIELDS,row,actual) if x!=y])
    return dict(full=full,streams=streams,episodes=count,formal=formal,customers=persons,
                seeds=len(keys),replayed=len(jobs),replayed_episodes=sum(a[2] for a,_ in jobs))


if __name__=="__main__":
    emit(verify("--all" in sys.argv))
