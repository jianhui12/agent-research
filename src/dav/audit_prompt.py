"""随机化一次追问，固定数量的独立历史抽样。配对真值只供离线核对。"""
from math import sqrt
from random import Random
from statistics import mean, stdev
from collections import Counter
import json

from .audit_world import World, Law

REPS = 16
N = 4096
CASES = dict(good=Law(sensitivity=(.94, .92), fresh=.42),
             weak=Law(sensitivity=(.92, .25), fresh=.42),
             blind=Law(sensitivity=(0.,), fresh=.42))


def potential(i, seed, law, prompt):
    env = World(i, seed, law, 4)
    a = env.step("T")
    b = None if a == "quit" else env.step(prompt)
    if not env.view()["done"]:
        env.step("S")
    m = env.metrics()
    pair = a == "clear" and b == "change"
    # 只有模拟器可为两个干预同时产生真值。
    return dict(public=int(b == "change"), old=int(m["initial"] > 0),
                new=int(m["fresh"] > 0), mix=int(m["fresh"] > 0 and m["initial"] > 0),
                pair=int(pair), added=int(pair and m["first_change"] == 2))


def block(seed, law, n=N):
    if n <= 0 or n % 32:
        raise ValueError("equal allocation")
    ids = list(range(n))
    Random(71*seed+9).shuffle(ids)
    size = n//2
    rows = {}
    truth = Counter()
    for z, arm in enumerate(("T", "V")):
        group = ids[z*size:(z+1)*size]
        picked = set(Random(233*seed+13+z).sample(group, size//16))
        log = Counter()
        for i in group:
            p = [potential(i, seed, law, op) for op in ("T", "V")]
            for k in ("public", "new"):
                truth[k] += p[1][k]-p[0][k]
            truth["induced"] += int(p[1]["public"] and not p[0]["public"])
            truth["suppressed"] += int(p[0]["public"] and not p[1]["public"])
            log["public"] += p[z]["public"]
            log["pair"] += p[z]["pair"]
            log["pair_new_offline"] += p[z]["added"]
            if i in picked:
                log["sample"] += 1
                for k in ("new", "mix", "old"):
                    log[k] += p[z][k]
        rows[arm] = dict(log)
    rows["truth"] = dict(truth)
    return rows


def interval(vals):
    avg = mean(vals)
    e = 2.13145*stdev(vals)/sqrt(REPS)
    return [round(x, 6) for x in (avg, avg-e, avg+e)]


def main():
    out = {}
    for j, (name, law) in enumerate(CASES.items()):
        blocks = [block(117101+j*100+k, law) for k in range(REPS)]
        rows = {arm: {key: sum(b[arm][key] for b in blocks) for key in blocks[0][arm]}
                for arm in ("T", "V", "truth")}
        rows["diff"] = {key: interval([200*(b["V"][key]-b["T"][key])*
                         (1 if key == "public" else 16)/N for b in blocks])
                        for key in ("public", "new", "old", "mix")}
        rows["raw"] = [[b[arm][k] for arm in ("T", "V") for k in ("public", "new", "old", "mix")]
                       for b in blocks]
        out[name] = rows
    print(json.dumps(dict(n=N, reps=REPS, cases=out), separators=(",", ":")))


if __name__ == "__main__":
    main()
