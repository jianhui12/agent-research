"""独立验证，分组运行。全局常数、种子、对照均在首次执行前冻结。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import expm1
import json
import sys

from .audit_calibrate import Calibrated, Method
from .audit_policy import Policy, Service
from .audit_price import LAM, Account, price
from .audit_prompt import interval, REPS
from .audit_run import stream, SCENES
from .audit_second import World as External

N = 8192
ALT = ("reverse", "bursts", "loss", "corrupt")
BASE = Method(eta=.003)


class AuditOnly(Account):
    """仅核查命中扣费。为直接扣费取零提高抽查率，没名额即停。"""
    def quote(self, requested, q):
        if not self.left:
            return None
        limit = max(0., .55*self.cash-1e-8)
        floor = expm1(LAM)/(expm1(LAM)-expm1(-LAM*limit))
        return price(min(1., max(requested, floor+1e-10)), 0., limit, 0.)


class Single(Calibrated):
    def __init__(self, policy, n, cap, draw):
        super().__init__(policy, n, cap, draw)
        self.book = AuditOnly(cap)


ARMS = dict(dav=(BASE, Calibrated), t2=(Policy("t2"), Service),
            t3=(Policy("t3"), Service), neutral=(Policy("neutral"), Service),
            stay=(Method(route=False), Calibrated),
            raw=(replace(BASE, feedback=False), Calibrated),
            binary=(replace(BASE, labels=False), Calibrated),
            once=(replace(BASE, renew=False), Calibrated),
            flat=(replace(BASE, pace=False), Calibrated),
            free=(Policy("t3", gate=False), Service),
            onebill=(BASE, Single))

SUBSET = dict(main=tuple(ARMS)[:-1], alt=("dav", "t3", "neutral", "stay", "raw", "binary"),
              sweep=("dav", "onebill", "t3"))
FIELDS = ("success", "wrong", "writes", "steps", "audits", "rescued", "wrong_old",
          "wrong_new", "early", "quit", "amended", "amended_ok", "double", "double_ok",
          "limited", "v", "depth", "refused", "renewals", "certified", "used", "after_cap",
          "bad_after", "missing", "low", "pre", "shock", "tail", "blocked", "stale",
          "score_n", "score_bad", "score_sum", "score_sq", "raw_sum", "raw_sq", "direct",
          "paid", "switch", "end")
RAW = ("success", "wrong", "steps", "limited", "audits", "score_n", "score_bad", "score_sum")
BUDGETS = (0, 256, 512, 1024, 2048)


def design(group, j, k):
    if not (0 <= k < REPS):
        raise ValueError("bad block")
    if group == "main":
        return SCENES[j], 118101+100*j+k, 1024, None
    if group == "alt":
        return ALT[j], 119101+100*j+k, 1024, External
    if group == "sweep":
        return "back", 120101+k, BUDGETS[j], None
    raise ValueError(group)


def trial(job):
    group, j, k = job
    scene, seed, cap, second = design(group, j, k)
    result = {}
    for name in SUBSET[group]:
        policy, factory = ARMS[name]
        result[name] = stream(scene, seed, N, policy, cap, second, factory)
    return result


def pack(rows):
    d = dict(total=[round(sum(t[k] for t in rows), 7) for k in FIELDS],
             records=[[round(t[k], 6) for k in RAW] for t in rows])
    return d


def report(group, label, rows):
    cells = {}
    for arm in SUBSET[group]:
        data = [x[arm] for x in rows]
        item = pack(data)
        if arm != "free":
            item.update(peak=round(max(t["peak"] for t in data), 7),
                        early=round(max(t["early_peak"] for t in data), 7),
                        floor=round(min(t["floor"] for t in data), 7),
                        violations=[i for i, t in enumerate(data) if t["violation"]],
                        excess=[i for i, t in enumerate(data) if t["over"]])
        cells[arm] = item
    return cells


def summarize(group, results):
    labels = {"main": SCENES, "alt": ALT, "sweep": list(map(str, BUDGETS))}[group]
    cells = {}
    diff = {}
    for j, label in enumerate(labels):
        block = results[j*REPS:(j+1)*REPS]
        cells[label] = report(group, label, block)
        diff[label] = {a: interval([100*(row["dav"]["success"]-row[a]["success"])/N
                                    for row in block]) for a in SUBSET[group][1:]}
    total = {}
    if group == "main":
        for a in SUBSET[group][1:]:
            total[a] = {}
            for key in ("success", "wrong", "steps", "limited", "audits"):
                total[a][key] = interval([100*sum(row["dav"][key]-row[a][key]
                                         for row in results[k::REPS])/(N*len(labels))
                                         for k in range(REPS)])
    return dict(group=group, n=N, reps=REPS, keys=FIELDS, raw=RAW,
                cells=cells, diff=diff, total=total)


def main(group):
    n = {"main": len(SCENES), "alt": len(ALT), "sweep": len(BUDGETS)}[group]
    jobs = [(group, j, k) for j in range(n) for k in range(REPS)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(trial, jobs))
    print(json.dumps(summarize(group, results), separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1])
