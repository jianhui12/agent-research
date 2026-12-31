"""v79 分开检验费用集中度与核实深度。"""
from .panel_analysis import compare
from .panel_run import run
import json


NAMES = ("ordinary", "blind", "rotate", "queues", "shock", "cluster", "switch")
ARMS = ("guard", "static", "buffer", "cautious", "both")


def sample():
    rows, paired, seeds = {}, {}, {}
    for k, name in enumerate(NAMES):
        start = 281100+100*k
        seeds[name] = list(range(start, start+12))
        out = run([name], ARMS, seeds[name], 24576, workers=8)
        rows.update(out["rows"])
        paired.update(out["paired"])
    out = dict(n=24576, quota=384, budget=12, rows=rows, seeds=seeds, paired=paired)
    out["ci"] = {}
    for group, names in (("all", NAMES), ("main", NAMES[:5]), ("shift", NAMES[5:])):
        for a, b in (("both", "guard"), ("both", "static"), ("buffer", "guard"),
                     ("cautious", "guard"), ("both", "cautious")):
            out["ci"][group+"/"+a+"/"+b] = compare(out, names, a, b)
    return out


if __name__ == "__main__":
    print(json.dumps(sample(), sort_keys=True, separators=(",", ":")))
