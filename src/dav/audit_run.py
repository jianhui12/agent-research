"""单个服务流及开发场景。评分器能访问终局，策略只能读公开事件。"""
from collections import Counter
import json
from random import Random

from .audit_world import World, Law
from .audit_policy import Policy, Service
from .audit_price import WARM

SCENES = ("steady", "birth", "late", "joint", "zero", "back")


def laws(case, seed):
    rng = Random(seed*103+2)
    a = rng.uniform(.25, .44)
    old = (a, .33, .21, .46-a)
    base = Law(old, (.94,), .10, rng.uniform(.022, .044), .18)
    deeper = (.08, .21, .32, .39)
    if case == "steady":
        return base, base
    changes = dict(birth=(old, (.94,), .82), late=(old, (.91, .52), .16),
                   joint=(deeper, (.71,), .46), zero=(deeper, (0.,), .28),
                   back=(deeper, (.65,), .34))
    return base, Law(*changes[case], base.quit, .22)


def play(a, env):
    a.begin()
    view = env.view()
    while not view["done"]:
        action = a.action(view)
        event = env.step(action)
        after = env.view()
        a.observe(view, action, event, after)
        view = after
    return env.metrics()


def stream(case, seed, n, policy, cap, external=None, factory=Service):
    layout = Random(5071*seed+39)
    a = factory(policy, n, cap, Random(19*seed+223).random)
    if external is None:
        x, y = laws(case, seed)
        switch = int(layout.uniform(.24, .36)*n)
        end = int(.68*n) if case in ("back", "zero") else n
    else:
        switch, end = n//4, n*3//4
    g, t = a.book, Counter()
    crossed = False
    peak = early = 0.
    for i in range(n):
        b = layout.randint(8, 12)
        hit = switch <= i < end
        w = World(i, seed, y if hit else x, b) if external is None else external(i, seed, case, b)
        m = play(a, w)
        t.update(m)
        if m["success"]:
            t["shock" if hit else ("tail" if i >= end else "pre")] += 1
            if t["steps"] <= 6*n and t["wrong"] <= n//40:
                t["limited"] += 1
        if a.left_at and i+1 > a.left_at:
            t["after_cap"] += m["success"]
            t["bad_after"] += m["wrong"]
        if m["audits"] and m["success"]:
            t["rescued"] += 1
        if a.ticketed:
            # 实际线上只有抽中者见标签；下列评价仅供离线使用。
            forecast, p, outcome = a.ticketed
            if outcome == "written" and p > 0:
                t["score_n"] += 1
                t["score_bad"] += m["wrong"]
                t["score_sum"] += forecast
                t["score_sq"] += (forecast-m["wrong"])**2
                raw = getattr(a, "uncorrected", forecast)
                t["raw_sum"] += raw
                t["raw_sq"] += (raw-m["wrong"])**2
            if outcome != "missing" and p > 0:
                dirty = m["wrong"] if outcome == "written" else int(outcome != "clean")
                t["pred_n"] += 1
                t["brier"] += (forecast-dirty)**2
                t["actual"] += dirty
                t["forecast"] += forecast
                t["null_brier"] += (.05-dirty)**2
        if policy.gate:
            if g.writes != t["writes"] or t["audits"] != cap-g.left:
                raise RuntimeError("unaccounted ledger event")
            crossed |= t["wrong"] > g.upper()+1e-8
        if t["writes"] >= WARM:
            peak = max(peak, t["wrong"]/t["writes"])
        elif t["writes"]:
            early = max(early, t["wrong"]/t["writes"])
    if (t["stale"] or t["blocked"] or t["writes"] != t["receipt"] or
            t["writes"] != t["wrong"]+t["success"] or t["audits"] > cap):
        raise RuntimeError("terminal invariant")
    t.update(v=a.v_count, depth=a.depth, refused=a.refused, renewals=a.renewals,
             certified=g.safe, used=int(g.left == 0), depleted=a.left_at or 0,
             low=int(t["writes"] < WARM), peak=peak, early_peak=early,
             violation=int(crossed), over=int(peak > .10), upper=g.upper(), cash=g.cash,
             paid=g.paid, direct=g.blind, floor=g.floor, switch=switch, end=end)
    return t


DEV = {k: Policy(mode=k) for k in ("t1", "t2", "t3", "t4", "v2", "neutral",
                                   "public", "binary", "source", "source3")}
DEV["unpaced"] = Policy(pace=False)


def main():
    keys = ("success", "wrong", "audits", "steps", "refused", "depleted", "v", "depth",
            "violation", "over", "tail")
    data = {}
    for j, case in enumerate(SCENES):
        data[case] = {}
        for name, rule in DEV.items():
            row = stream(case, 117501+j, 4096, rule, 512)
            data[case][name] = [row[k] for k in keys]
    print(json.dumps(dict(n=4096, keys=keys, data=data), separators=(",", ":")))


if __name__ == "__main__":
    main()
