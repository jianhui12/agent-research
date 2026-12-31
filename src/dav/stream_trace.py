"""事后复核主臂原始流。对照冻结结果，不为策略提供任何标签。"""
import json
from math import log
from pathlib import Path

from .stream_dev import CASES, run
from .stream_guard import DELTA, LAMBDA, SLOPE, START
from .stream_hold import MAIN, N, REPS, Limits
from .stream_pair import Online


def replay(case, seed, n, ref=None):
    services = []
    cuts = Limits(n)
    states = dict(first=None, peak=None, final=None, uniform=None, early=0, mature=0,
                  max_after=0., start=None, incorrect=0)
    success = 0

    def factory(rule, draw):
        services.append(Online(rule, draw))
        return services[0]

    def audit(i, m):
        nonlocal success
        success += m["success"]
        cuts(i, m)
        g = services[0].guard
        w, b = g.writes, cuts.wrong
        upper = g.upper()
        if b > upper+1e-9:
            record = [i+1, w, b, round(g.paid, 5), round(upper, 5)]
            if states["first"] is None:
                states["first"] = record
            if states["peak"] is None or b-upper > states["peak"][2]-states["peak"][4]+1e-5:
                states["peak"] = record
        if b > SLOPE*w+START-log(DELTA)/LAMBDA and states["uniform"] is None:
            states["uniform"] = i+1
        if w >= 2271:
            if states["start"] is None:
                states["start"] = i+1
            states["max_after"] = max(states["max_after"], b/w)
            states["mature"] |= int(10*b > w)
        else:
            states["early"] |= int(10*b > w)
        if i+1 == n:
            states["final"] = [w, b, round(upper, 5)]
            states["incorrect"] = int(b > upper+1e-9)

    m = run(MAIN, case, seed, n, factory, audit)
    if ref is not None:
        actual = [success, cuts.wrong, cuts.steps, m["post_success"], cuts.joint_cap,
                  cuts.step_cap, cuts.wrong_cap]
        if ref != actual or bool(states["peak"]) != bool(m["violation"]):
            raise AssertionError("replay mismatch")
    return states


def main():
    root = Path(__file__).resolve().parents[2]/"docs"/"stream"
    src = json.loads((root/"hold63.json").read_text(encoding="utf-8"))
    rows = {}
    for j, case in enumerate(CASES[:-1]):
        for k in range(REPS):
            seed = 116351+100*j+k
            ref = src["cells"][case]["both"]["raw"][k]
            rows[seed] = replay(case, seed, N, ref)
    out = {key: sum(bool(t[key]) for t in rows.values()) for key in
           ("first", "uniform", "early", "mature", "incorrect", "start")}
    out.update(total=len(rows), max_after=max(t["max_after"] for t in rows.values()),
               last_start=max(t["start"] or 0 for t in rows.values()),
               detail={s: t for s, t in rows.items() if t["first"] or t["uniform"] or t["mature"]})
    print(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
