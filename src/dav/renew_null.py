"""独立的探测子过程校验。无用户流、无历史回查、没有可复用的订单。"""
from concurrent.futures import ProcessPoolExecutor
import json
from math import sqrt
from random import Random
from .renew_watch import Watch

RATES = (.30, .3125, .20, .10)
REPS = 100000


def interval(count, n):
    p, z = count/n, 1.96
    center = (p+z*z/(2*n))/(1+z*z/n)
    w = z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [round(100*max(0., center-w), 5), round(100*min(1., center+w), 5)]


def sample(args):
    p, reps, seed, horizon = args
    rand = Random(seed).random
    unlock = streak = 0
    for _ in range(reps):
        gate, longest, current = Watch(horizon), 0, 0
        for j in range(horizon):
            bad = rand() < p
            if gate.locked:
                gate.probe(j, bad)
            current = 0 if bad else current+1
            if current > longest:
                longest = current
        unlock += not gate.locked
        streak += longest >= 14
    return unlock, streak


def run():
    chunks, horizon = 16, 384
    jobs = [(p, REPS//chunks, 390900+100*i+j, horizon)
            for i, p in enumerate(RATES) for j in range(chunks)]
    with ProcessPoolExecutor(max_workers=8) as pool:
        counts = list(pool.map(sample, jobs))
    report = {}
    for i, p in enumerate(RATES):
        a, b = map(sum, zip(*counts[i*chunks:(i+1)*chunks]))
        report[str(p)] = dict(watch=a, streak=b, wilson=interval(a, REPS))
    return dict(reps=REPS, horizon=horizon, rates=report)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
