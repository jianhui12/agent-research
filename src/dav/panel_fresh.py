"""独立的动态信任对照。"""
import json
from .panel_run import run


def fresh():
    rows, paired, seeds = {}, {}, {}
    for k, name in enumerate(("ordinary", "blind", "queues", "switch")):
        base = 280100+100*k
        seeds[name] = list(range(base, base+10))
        out = run([name], ("mix", "guard", "flat"), seeds[name], 24576, workers=8)
        rows.update(out["rows"])
        paired.update(out["paired"])
    return dict(n=24576, quota=384, budget=12, rows=rows, seeds=seeds, paired=paired)


if __name__ == "__main__":
    print(json.dumps(fresh(), sort_keys=True, separators=(",", ":")))
