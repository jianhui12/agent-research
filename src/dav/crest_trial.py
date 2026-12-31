"""正式确认。只保留会重算和报告的逐流字段。"""
import sys
from .crest_run import FIELDS,ADDED,batch,emit
from .tide_stats import compare

PRIMARY="surge"
CORE=("stable","slow","restart","mismatch","blind","late","return")
STRESS=("chronic","corrupt","offset")
N=24576
CORE_ARMS=("mix","serial","fixed","quiet","spread","surge","private","short","narrow","instant")
SAVE=tuple("success wrong writes n stale blocked amended_ok double_ok used waiting freeze bad_n bad_writes bad_errors dangerous opens miss violate warm audit_alarm gap_alarm wrong_after safe_wait audit pair hist fresh2 probe selected hidden_error bursts spent_at_gap limited".split())


def options(part):
    scenes=CORE if part!="stress" else STRESS
    if part=="main":
        arms=CORE_ARMS
        offset,number,price=705000,32,5
    elif part=="stress":
        arms=CORE_ARMS
        offset,number,price=710000,32,5
    elif part in ("double","triple"):
        arms=("fixed","surge","spread","narrow","instant")
        offset,number,price=705000,32,8 if part=="double" else 12
    else:
        raise ValueError("not an analysis")
    return scenes,arms,{s:list(range(offset+100*i,offset+100*i+number)) for i,s in enumerate(scenes)},price


def summary(d,part):
    scenes,arms,_,_=options(part)
    if part=="stress": return {}
    a=PRIMARY
    stats={a+"/"+b:compare(d,a,b,scenes) for b in arms if b!=a}
    if part=="main":
        for s in scenes:
            stats[s]=compare(d,a,"mix",[s])
        for u,v in (("surge","spread"),("surge","fixed"),("surge","private"),
                    ("narrow","short"),("fixed","quiet")):
            stats[u+"/"+v]=compare(d,u,v,scenes)
    return stats


def trial(part):
    scenes,arms,seeds,price=options(part)
    d=batch(scenes,arms,seeds,n=N,price=price)
    d["stats"]=summary(d,part)
    pos=[(FIELDS+ADDED).index(f) for f in SAVE]
    d["paired"]={k:[[r[j] for j in pos] for r in v] for k,v in d["paired"].items()}
    d["fields"]=SAVE
    return d


if __name__=="__main__":
    emit(trial(sys.argv[1]))
