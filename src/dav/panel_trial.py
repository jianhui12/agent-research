"""先冻结场景和策略，再按场景做成对试验。"""
import json
import sys
from .panel_run import run

MAIN = ("ordinary", "blind", "rotate", "queues", "shock")
ARMS = ("guard", "static", "joint", "flat", "sameRate", "fullBill", "prefix3", "three", "raw")
SHIFT = ("cluster", "switch", "tainted", "breach")
SECOND = ("guard", "static", "flat", "prefix3", "always", "late", "raw")
N, REPS = 24576, 12


def settings(key):
    if key == "main":
        return MAIN, ARMS, 277100
    if key == "transfer":
        return SHIFT, SECOND, 278100
    if key == "quota":
        return ("rotate", "queues"), ("guard", "static"), 279100
    raise ValueError(key)


def trial(key):
    names, arms, base = settings(key)
    rows, paired, seeds = {}, {}, {}
    for j, name in enumerate(names):
        # 第二环境仅更换回溯标签的配对破坏；其它主场景使用互异客户键。
        offset = 1 if name == "tainted" else j
        seeds[name] = list(range(base+100*offset, base+100*offset+REPS))
        for div in ((256, 128, 64, 32) if key == "quota" else (64,)):
            out = run([name], arms, seeds[name], N, divisor=div, workers=8)
            for field, database in (("rows", rows), ("paired", paired)):
                for tag, v in out[field].items():
                    suffix = "-"+str(div) if key == "quota" else ""
                    database[tag.replace("/", suffix+"/")] = v
    return dict(n=N, seeds=seeds, budget=12, rows=rows, paired=paired,
                quota=[N//k for k in (256, 128, 64, 32)] if key == "quota" else N//64)


if __name__ == "__main__":
    print(json.dumps(trial(sys.argv[1]), sort_keys=True, separators=(",", ":")))
