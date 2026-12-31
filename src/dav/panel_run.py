"""有限回溯的独立客户流。每个作业只运行一个策略、一条流。"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import blake2b
from heapq import heappop, heappush
import json
from .panel_world import World, Law
from .panel_agent import Agent
from .panel_risk import Interval, WARM


def stream(name, n):
    ordinary = Law(sensitivity=(.93,), blind=.04, lost=.004)
    shift = Law(sensitivity=(.62,), blind=.46, fresh=.2, lost=.006, hide=.08)
    if name == "ordinary":
        return World, lambda i: ordinary
    if name == "blind":
        return World, lambda i: ordinary if i < n//4 else shift
    if name == "rotate":
        a, b = (Law(sensitivity=(.74,), blind=.18, detect=d, dropout=t, lost=.009,
                    false=(.08, .08), hide=.08)
                for d, t in [((.27, .94), (.02, .25)), ((.94, .27), (.25, .02))])
        return World, lambda i: (a, b)[(i//1024) % 2]
    if name == "queues":
        law = Law(sensitivity=(.81,), blind=.14, delay=200, lost=.017, more_lost=.33,
                  hide=.08, false_gold=.006, slow=(.42, .38), dropout=(.18, .16))
        return World, lambda i: law
    if name in ("shock", "breach"):
        crash = Law(sensitivity=(.06,), blind=.77, hide=.09 if name == "shock" else .98,
                    lost=.005, delay=96)
        return World, lambda i: crash if n//4 <= i < 3*n//4 else ordinary
    if name in ("cluster", "switch", "tainted"):
        from .panel_shift import ShiftWorld
        return ShiftWorld, lambda i: name
    raise ValueError(name)


def game(env, agent, tick, budget):
    gen = agent.decide(tick, budget)
    op = next(gen)
    snapshot = None
    while True:
        if op == "P":
            snapshot = env.view()["values"][:6]
        if op == "T":
            snapshot = None
        if op == "W":
            obs = env.view()
            assert obs["ticket"] and snapshot == obs["values"][:6] and obs["left"] >= 2
        ans = env.step(op)
        if ans in ("receipt", "stop", "quit", "blocked"):
            break
        op = gen.send(ans)
    return env.metrics()


def job(args):
    name, seed, n, budget, quota, arm = args
    make, law = stream(name, n)
    agent = Agent(arm, n, quota)
    ledger = agent.ledger
    buckets = [Interval() for _ in range(3)]
    errors, total = [0, 0, 0], Counter()
    queue = []
    keys = ("success", "wrong", "writes", "stale", "blocked", "quit", "steps", "checks",
            "early", "panels", "panel_bad", "panel_clear", "both_clear_bad", "waits",
            "double", "double_ok", "wrong_old", "wrong_new")
    fail = hot = tail = crossed = 0

    def monitor():
        nonlocal fail, hot, tail, crossed
        w, b = ledger.n, total["wrong"]
        if b > ledger.bound+1e-7:
            fail = 1
        if w >= WARM:
            hot = 1
            if b > .10*w+1e-7:
                tail = 1
        for j, bucket in enumerate(buckets):
            if errors[j]+1e-7 < bucket.lower or errors[j]-1e-7 > bucket.upper:
                crossed = 1

    def deliver(t):
        while queue and queue[0][0] <= t:
            now, origin, p, g, label, stake = heappop(queue)
            ledger.settle(origin, label)
            buckets[g].arrive(stake, label)
            agent.trust.observe(now, origin, p, g, label)
            if agent.mix:
                agent.mix.update(origin, int(label != "clean"))
            total["ref_"+label] += 1
            monitor()

    for i in range(n):
        if queue and queue[0][0] <= i:
            deliver(i)
        if ledger.open:
            total["busy"] += 1
        env = make(i, seed, law(i), budget)
        r = game(env, agent, i, budget)
        for k in keys:
            total[k] += r[k]
        if r["writes"]:
            g, z, pred, votes = agent.last
            u = int.from_bytes(blake2b(f"panel75/{seed}/{i}".encode(), digest_size=8).digest(),
                               "little") >> 11
            a = ledger.post(i, z, u/(1 << 53))
            stake = buckets[g].add(z.p, a)
            errors[g] += r["wrong"]
            total["no_chance"] += z.p == 0
            if g == 0 and votes != "00":
                raise AssertionError("report stratum")
            if i >= 3*n//4:
                total["recovery"] += r["success"]
            if a:
                if agent.mix:
                    agent.mix.assign(i, z.p, agent.token)
                lag, label = env.reference()
                heappush(queue, (i+lag, i, z.p, g, label, stake))
                loss = (pred-(label != "clean"))**2
                prior = ((.018, .035, .08)[g]-(label != "clean"))**2
                total["score"] += loss
                total["htloss"] += loss/z.p
                total["htprior"] += prior/z.p
                total["htmass"] += 1/z.p
            monitor()
    total["pending"] = len(queue)
    deliver(float("inf"))
    if ledger.open or ledger.n != total["writes"] or total["success"]+total["wrong"] != ledger.n:
        raise AssertionError("invalid reconciliation")
    if total["blocked"] or total["stale"] or ledger.spent > quota:
        raise AssertionError("authorization failure")
    total.update(dict(n=n, pause=agent.pause, forfeit=agent.forfeit, probed=agent.probed,
                      saved=getattr(ledger, "releases", 0), used=ledger.spent,
                      fail=fail, hot=hot, tail=tail, crossed=crossed, debt=ledger.low < -1e-7,
                      bound=ledger.bound, peak=ledger.peak, streams=1))
    for g, bucket in enumerate(buckets):
        total["size"+str(g)] = bucket.n
        total["bad"+str(g)] = errors[g]
        total["upper"+str(g)] = bucket.bounds()[1]
        total["lower"+str(g)] = bucket.bounds()[0]
    if agent.mix:
        gap, limit = agent.mix.regret()
        assert gap <= limit+1e-8
        total.update(dict(gap=gap, limit=limit, lanes=agent.mix.max_busy,
                          same_recent=agent.mix.totals[1]/.01, same_public=agent.mix.totals[2]/.01))
    for k, count in enumerate(agent.depth):
        total["depth"+str(k+1)] = count
    return name, arm, seed, dict(total)


def run(names, arms, seeds, n, budget=12, divisor=64, workers=6):
    jobs = [(name, seed, n, budget, n//divisor, arm)
            for name in names for seed in seeds for arm in arms]
    totals = defaultdict(Counter)
    paired = defaultdict(list)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name, arm, seed, result in pool.map(job, jobs):
            tag = name+"/"+arm
            totals[tag].update(result)
            paired[tag].append([result[x] for x in ("success", "wrong", "writes", "used")])
    rows = {k: {a: round(b, 6) for a, b in v.items()} for k, v in totals.items()}
    return dict(n=n, budget=budget, quota=n//divisor, seeds=list(seeds),
                rows=rows, paired=paired)


if __name__ == "__main__":
    print(json.dumps(run(["ordinary", "blind", "rotate", "queues", "shock"],
                         ["one", "two", "three", "adaptive", "frozen", "late", "raw"],
                         range(173010, 173014), 6144), sort_keys=True, separators=(",", ":")))
