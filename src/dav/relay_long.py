"""同客户放大名额的长流与违约诊断。"""
from .relay_stats import compare
from .relay_run import run,emit
SCENES=("frequent","pulses","silent","collapse")
ARMS=("sentinel","monitor","priced","loose")
LEVELS=(768,1536)


def summarize(d):
    out = {}
    for arm in ARMS[1:]:
        out[arm] = compare(d,"sentinel",arm,SCENES[:-1])
    for s in SCENES:
        out[s] = compare(d,"sentinel","monitor",[s])
    return out


def paired_cost(low, high):
    assert low["seeds"] == high["seeds"]
    f = dict(low,paired=dict(low["paired"]))
    for s in SCENES:
        f["paired"][s+"/double"] = high["paired"][s+"/sentinel"]
    return compare(f,"double","sentinel",SCENES[:-1])


if __name__ == "__main__":
    sets = [run(SCENES,ARMS,399100,16,n=49152,quota=q) for q in LEVELS]
    for d in sets:
        d["ci"]=summarize(d)
    emit(dict(low=sets[0],high=sets[1],delta=paired_cost(*sets)))
