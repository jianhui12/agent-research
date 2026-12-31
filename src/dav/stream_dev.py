"""开发流。通过最小事件接口交互，终止后才向离线记录器分发评分。"""
from collections import Counter
import json
from random import Random

from .stream_policy import Rule, Service
from .stream_world import Law, StreamWorld

CASES = ("steady", "mix", "late", "third", "joint", "decouple", "censor")


def scenario(case, seed):
    """切换时间、用户成分、掉线率均在规则外产生。"""
    rng = Random(38461*seed+91)
    if case not in CASES:
        raise ValueError(case)
    w = rng.uniform(0., 1.)
    q = rng.uniform(.026, .054)
    base = Law((.34-.1*w, .35, .19+.06*w, .12+.04*w),
               (0., .20+.3*w, .55+.2*w, .8), (.04,), quit=q)
    if case == "steady":
        return base, base
    mix = case in ("mix", "joint", "decouple", "censor")
    theta = (.04,) if case == "mix" else (.04, .04, 1., .04) if case == "third" else (.04, .99)
    return base, Law((.05, .13+.1*w, .33, .49-.1*w) if mix else base.probs,
                     (0., .89, .96, .99) if mix else base.mute, theta,
                     quit=q, control=(.04,) if case == "decouple" else None,
                     censor=.48 if case == "censor" else 0.)


def transact(service, world):
    service.begin()
    while True:
        view = world.view()
        if view["done"]:
            return world.metrics()
        op = service.action(view)
        service.observe(view, op, world.step(op))


def run(rule, case, seed, length, factory=Service, sink=None):
    before, after = scenario(case, seed)
    layout = Random(seed*1847+52)
    split = int(length*layout.uniform(.30, .46))
    coins = Random(19243*seed+81)
    agent = factory(rule, coins.random)
    g = agent.guard
    totals = Counter()
    crossing = False
    max_gap = -1e9
    for i in range(length):
        env = StreamWorld(i, seed, before if i < split else after, layout.randrange(8, 13))
        m = transact(agent, env)
        totals.update(m)
        for key in ("success", "wrong", "writes"):
            if i >= split:
                totals["post_"+key] += m[key]
        if rule.guarded:
            if totals["writes"] != g.writes or g.floor < -1e-8:
                raise AssertionError("accounting invariant")
            gap = totals["wrong"]-g.upper()
            max_gap = max(max_gap, gap)
            crossing |= gap > 1e-9
        if sink is not None:
            sink(i, m)
    out = dict(totals, size=length, split=split, renewals=agent.renewals,
               recovered=agent.recovered, audit=g.audit, hits=g.hits, exits=g.exits,
               raised=g.raised, paid=round(g.paid, 5), floor=round(g.floor, 5),
               upper=round(g.upper(), 5) if rule.guarded else None,
               violation=int(crossing) if rule.guarded else None,
               max_gap=round(max_gap, 6) if rule.guarded else None,
               alarm=[a.flag for a in agent.alarms.values()],
               trials=[a.n for a in agent.alarms.values()])
    if out["stale"] or out["blocked"] or out["success"]+out["wrong"] != out["writes"]:
        raise AssertionError("terminal invariant")
    return out


DEV = dict(one=Rule(), two=Rule(clears=2), three=Rule(clears=3),
           alarm=Rule(adapt=True), tight=Rule(pressure=True),
           both=Rule(adapt=True, pressure=True), exit=Rule(adapt=True, pressure=True, robust=True))


def main():
    rows = {}
    names = ("success", "wrong", "writes", "post_success", "post_wrong", "audit",
             "floor", "paid", "upper", "violation", "steps", "raised", "alarm", "trials")
    for j, case in enumerate(CASES):
        rows[case] = {}
        for arm, rule in DEV.items():
            m = run(rule, case, 116101+j, 2048)
            rows[case][arm] = [m[key] for key in names]
    print(json.dumps(dict(length=2048, keys=names, cases=rows), separators=(",", ":")))


if __name__ == "__main__":
    main()
