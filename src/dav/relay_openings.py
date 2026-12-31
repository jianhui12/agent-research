"""补查有隐蔽复发的全部组。既核对原交易字段，也分解解锁瞬间的真实状态。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from .relay_run import FIELDS, emit, run_one
from .relay_verify import read, check

SCENES = {"silent", "pulses", "relapse", "surprise"}


def score(args):
    c = Counter()
    row = run_one(args, c)
    assert c["continuous"] == row[FIELDS.index("early")]
    assert sum(c.values()) == row[FIELDS.index("opens")]
    return row, [c[k] for k in ("continuous", "new", "clear")]


def compare():
    long = read("long99")
    jobs = [(args,row) for d in (read("shift97"), long["low"], long["high"])
            for args,row in check(d,True) if args[0] in SCENES]
    events = {}
    changes = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for (args,before),(row,counts) in zip(jobs,ex.map(score,(a for a,_ in jobs)),strict=True):
            scene,seed,n,quota,arm = args
            for key,old,x in zip(FIELDS,before,row,strict=True):
                if old != x:
                    assert key=="early" and scene=="silent" and x>old, (args,key,old,x)
                    changes.append([scene,seed,quota,arm,old,x])
            events.setdefault(f"{quota}/{scene}/{arm}",[]).append(counts)
    return dict(fields=["continuous","new","clear"],paired=events,changes=changes,
                streams=len(jobs),episodes=sum(args[2] for args,_ in jobs))


if __name__ == "__main__":
    emit(compare())
