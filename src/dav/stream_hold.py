"""预先固定的独立流。只在评分器内截断轨迹。"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from statistics import mean, stdev
from math import sqrt
import json

from .stream_dev import run, CASES
from .stream_pair import Online, Plan

N, REPS = 6144, 16
MAIN = Plan()
ARMS = dict(both=MAIN, two=Plan(fixed=2, sentinel=0.), three=Plan(fixed=3, sentinel=0.),
            four=Plan(fixed=4, sentinel=0.), pair=Plan(old=False, sentinel=0.),
            old=Plan(pair=False), once=Plan(renew=False),
            free=Plan(guarded=False), exit=Plan(robust=True))
STRESS = {k: ARMS[k] for k in ("both", "exit", "free")}
TOTAL = ("success", "writes", "wrong", "steps", "early", "post_success", "post_wrong",
         "post_writes", "quit", "checks", "controls", "offers", "audit", "hits", "exits",
         "amended", "amended_ok", "double", "double_ok", "after_yes", "renewals", "recovered",
         "blocked", "stale", "receipt", "joint_cap", "step_cap", "wrong_cap", "below",
         "over10", "raised", "repeat", "yes_revised")
RAW = ("success", "wrong", "steps", "post_success", "joint_cap", "step_cap", "wrong_cap")
MON = ("alarm", "new", "activated", "trials", "pairs", "counter")


class Limits:
    """完整订单前缀。超出上限的一单及其后所有订单计为未完成。"""
    def __init__(self, n):
        self.w, self.s = n//50, (13*n)//2
        self.wrong = self.steps = self.joint_cap = self.step_cap = self.wrong_cap = 0

    def __call__(self, index, m):
        self.wrong += m["wrong"]
        self.steps += m["steps"]
        if self.steps <= self.s:
            self.step_cap += m["success"]
            if self.wrong <= self.w:
                self.joint_cap += m["success"]
        if self.wrong <= self.w:
            self.wrong_cap += m["success"]


def evaluate(rule, case, seed, n=N):
    log = []

    def make(policy, draw):
        log.append(Online(policy, draw))
        return log[0]

    cap = Limits(n)
    m = run(rule, case, seed, n, make, cap)
    a = log[0]
    if a.pending:
        raise AssertionError("unresolved pair")
    m.update(new=[p.flag for p in a.pairs.values()], pairs=[p.n for p in a.pairs.values()],
             counter=[p.n-p.hits for p in a.pairs.values()],
             activated=[a.activated.get(r) for r in range(2, 5)],
             below=int(m["writes"] < 2271), over10=int(m["wrong"]*10 > m["writes"]),
             joint_cap=cap.joint_cap, step_cap=cap.step_cap, wrong_cap=cap.wrong_cap)
    return m


def trial(args):
    j, k = args
    case = CASES[j]
    seed = 116351+100*j+k
    return {arm: evaluate(rule, case, seed) for arm, rule in
            (STRESS if case == "censor" else ARMS).items()}


def interval(diffs):
    """16 个独立重复区组，区组内各场景等权，每项为每客百分数差。"""
    if len(diffs) != REPS:
        raise ValueError("wrong number of blocks")
    x = mean(diffs)
    d = 2.13145*stdev(diffs)/sqrt(REPS)
    return [round(z, 6) for z in (x, x-d, x+d)]


def summarize(trials):
    out = dict(n=N, repetitions=REPS, keys=TOTAL, raw_keys=RAW, monitor_keys=MON,
               cells={}, intervals={}, monitors={})
    for case, rows in trials.items():
        head = [r["both"] for r in rows]
        out["monitors"][case] = [[m["split"], *[m[k] for k in MON]] for m in head]
        cell = out["cells"][case] = {}
        for arm in rows[0]:
            data = [r[arm] for r in rows]
            row = dict(total=[sum(m[k] for m in data) for k in TOTAL],
                       raw=[[m[k] for k in RAW] for m in data])
            if ARMS[arm].guarded:
                row.update(violations=sum(m["violation"] for m in data),
                           upper=round(sum(m["upper"] for m in data), 4),
                           floor=round(min(m["floor"] for m in data), 5),
                           worst=round(max(m["max_gap"] for m in data), 5))
            cell[arm] = row
    for arm in ARMS:
        if arm == "both":
            continue
        tab = out["intervals"][arm] = {}
        for k in RAW:
            vals = []
            for i in range(REPS):
                vals.append(100*mean(trials[c][i]["both"][k]-trials[c][i][arm][k]
                                     for c in CASES[:-1])/N)
            tab[k] = interval(vals)
    return out


def main():
    jobs = [(j, k) for j in range(len(CASES)) for k in range(REPS)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(trial, jobs))
    groups = {case: results[i*REPS:(i+1)*REPS] for i, case in enumerate(CASES)}
    print(json.dumps(summarize(groups), separators=(",", ":")))


if __name__ == "__main__":
    main()
