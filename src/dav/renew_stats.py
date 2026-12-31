"""成对整流重抽和下四分位服务指标，保留场景组成。"""
from random import Random
from math import ceil
from pathlib import Path
import json


def bottom(v):
    size = ceil(len(v)/4)
    return sum(sorted(v)[:size])/size


def contrast(data, scenes, a, b, field="success", reps=10000, scale=1):
    random = Random(20261231)
    j = data["fields"].index(field)
    mul = scale*100/(data["n"]*len(scenes))
    pairs = []
    for s in scenes:
        f = data["paired"]
        x, y = ([r[j] for r in f[s+"/"+arm]] for arm in (a, b))
        assert len(x) == len(y) == len(data["seeds"][s])
        pairs.append((x, y))

    def statistic(draw):
        avg = tail = 0.
        for x, y in pairs:
            m = len(x)
            if draw:
                idx = random.choices(range(m), k=m)
                x, y = [x[i] for i in idx], [y[i] for i in idx]
            avg += (sum(x)-sum(y))/m
            tail += bottom(x)-bottom(y)
        return avg*mul, tail*mul

    obs = statistic(False)
    samples = list(zip(*(statistic(True) for _ in range(reps))))
    out = {}
    for i, key in enumerate(("mean", "tail")):
        values = sorted(samples[i])
        out[key] = [round(v, 5) for v in
                    (obs[i], values[int(.025*reps)], values[int(.975*reps)-1])]
    out["wins"] = sum(i > j for x, y in pairs for i, j in zip(x, y))
    out["ties"] = sum(i == j for x, y in pairs for i, j in zip(x, y))
    return out


def report(paths):
    a, b, c = (json.loads(Path(p).read_text(encoding="utf8")) for p in paths)
    out = {}
    for name, dataset, arms in (
            ("main", a, ("legacy", "base", "full", "filter", "safe")),
            ("cost", c, ("legacy", "tight", "gate", "filter", "trim"))):
        scenarios = sorted(dataset["seeds"])
        for arm in arms:
            out[f"{name}/risk/{arm}"] = contrast(dataset, scenarios, "risk", arm)
        out[f"{name}/risk/errors"] = contrast(dataset, scenarios, "risk", "legacy", "wrong")
        out[f"{name}/risk/recovered"] = contrast(dataset, ["recovery"], "risk", "legacy", "ok2", scale=3)
        for scene in scenarios:
            out[f"{name}/{scene}"] = contrast(dataset, [scene], "risk", "legacy")
    for arm in ("legacy", "tight", "gate"):
        out["cost/trim/"+arm] = contrast(c, sorted(c["seeds"]), "trim", arm)
    for scene in ("cold", "handoff", "partial"):
        for arm in ("safe", "restart", "branch", "exact", "defer"):
            out[f"handoff/{scene}/{arm}"] = contrast(b, [scene], "risk", arm)
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(report(sys.argv[1:]), sort_keys=True, separators=(",", ":")))
