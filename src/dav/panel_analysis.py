"""按场景重抽配对的完整客户流。复算表中成功率差及区间。"""
from collections import Counter
from pathlib import Path
from random import Random
import json


def compare(data, names, a, b, repeats=10000):
    rng = Random(20261231)
    stats, diffs = [], []
    for arm in (a, b):
        total = Counter()
        for name in names:
            key = name+"/"+arm
            row = data["rows"][key]
            total.update(row)
            for j, field in enumerate(("success", "wrong", "writes", "used")):
                assert sum(z[j] for z in data["paired"][key]) == row[field]
        stats.append(total)
    for name in names:
        x, y = (data["paired"][name+"/"+s] for s in (a, b))
        assert len(x) == len(y)
        diffs.append([i[0]-j[0] for i, j in zip(x, y)])
    assert stats[0]["n"] == stats[1]["n"]
    scale = 100/stats[0]["n"]
    samples = sorted(scale*sum(sum(rng.choices(d, k=len(d))) for d in diffs)
                     for _ in range(repeats))
    return dict(delta=round(scale*(stats[0]["success"]-stats[1]["success"]), 5),
                low=round(samples[int(repeats*.025)], 5),
                high=round(samples[int(repeats*.975)-1], 5),
                wins=sum(x > 0 for d in diffs for x in d),
                ties=sum(x == 0 for d in diffs for x in d),
                wrong_delta=stats[0]["wrong"]-stats[1]["wrong"])


def report(files):
    result = {}
    tasks = {"main": (["ordinary", "blind", "rotate", "queues", "shock"], "guard",
                      ["static", "joint", "flat", "sameRate", "fullBill", "prefix3", "three"]),
             "transfer": (["cluster", "switch"], "guard", ["static", "flat", "prefix3"]),
             "fresh": (["ordinary", "blind", "queues", "switch"], "mix", ["guard", "flat"])}
    for key, (names, a, others) in tasks.items():
        data = json.loads(Path(files[key]).read_text(encoding="utf-8"))
        result[key] = {b: compare(data, names, a, b) for b in others}
        for name in names:
            result[key][name+"_"+others[0]] = compare(data, [name], a, others[0])
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(report(dict(zip(("main", "transfer", "fresh"), sys.argv[1:]))),
                     separators=(",", ":"), sort_keys=True))
