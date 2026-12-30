"""冻结策略后评估。客户内配对，客户间按模型、预算和线索分层。"""
from collections import Counter
from hashlib import blake2b
import json
from math import sqrt

from .revise_eval import evaluate
from .revise_game import Solution, graphs, response, robust
from .revise_graph import CAP, EQUAL, choose, observe
from .revise_model import BUDGETS, LIMIT, MODELS, REGIMES
from .revise_world import World

N = 4096
SEEDS = dict(zip(REGIMES, range(115501, 115507)))
FIELDS = ("n", "success", "writes", "wrong", "early", "quit", "stale", "blocked",
          "multi", "multi_ok", "yes_revised", "after_yes", "verified",
          "checks", "probes", "offers", "steps", "receipt")


def immediate(b, ask=False):
    if b < 3:
        return {"a": "S"}
    if ask and b >= 4:
        return {"a": "P", "next": {e: immediate(b-1) for e in ("change", "same")}}
    return {"a": "A", "next": {"yes": {"a": "W"}, "change": immediate(b-1)}}


def freeze(tree):
    if "next" not in tree:
        return tree
    return {"a": tree["a"], "next": {o: freeze(t) for o, t in tree["next"].items()
                                      if o != "change"}}


def build(bank):
    plans = {}
    for label, ask in (("now", False), ("once", True)):
        plans[label] = Solution([(1., {g: immediate(g[0], ask) for g in bank})], {})
    for label, w, opts in [
            ("nominal", (1., 0., 0.), {"models": (0,)}),
            ("ordinary", EQUAL, {"actions": "PA"}),
            ("equal", EQUAL, {}), ("local", EQUAL, {"local": True})]:
        plans[label] = Solution([(1., response(bank, w, **opts)[1])], {})
    for label, options in [("two", {"max_v": 2}), ("single", {"max_v": 1}),
                           ("no_pause", {"pause": False}), ("v55", {})]:
        plans[label] = robust(bank, **options)
    plans["freeze"] = Solution([(w, {g: freeze(t) for g, t in rules.items()})
                                for w, rules in plans["v55"].components], {})
    return plans


def exact(plans):
    report = {}
    for label, plan in plans.items():
        summary = {}
        for m in REGIMES:
            agg = Counter()
            mx = ma = 0.
            for w, rules in plan.components:
                for (h, b), tree in rules.items():
                    x = evaluate(tree, m, b, h)
                    for k in ("success", "wrong", "early", "repeat_ok"):
                        agg[k] += x[k]*w/len(rules)
                    mx = max(mx, x["max_write"])
                    ma = max(ma, x["max_approval"])
            if (label not in ("now", "once", "nominal") and m in (*MODELS, "blend")
                    and (mx > LIMIT+1e-10 or ma > CAP+1e-10)):
                raise RuntimeError("unsafe model-support leaf")
            summary[m] = dict(agg, max_write=mx, max_approval=ma)
        if plan.report:
            for m, v in zip(MODELS, plan.report["success"]):
                if abs(summary[m]["success"]-v) > 1e-9:
                    raise RuntimeError("dual and independent evaluation disagree")
        report[label] = summary
    return report


def lottery(seed, index):
    # 仅由驱动器选择一次策略树。不同于生成器的随机键。
    key = f"dav-policy-55/{seed}/{index}".encode("ascii")
    return (int.from_bytes(blake2b(key, digest_size=8).digest(), "big") >> 11)/2**53


def draw(plan, group, u):
    for weight, trees in plan.components:
        if u < weight:
            return trees[group]
        u -= weight
    return plan.components[-1][1][group]


def play(env, tree):
    stamp = None
    while True:
        v = env.view()
        if v["done"]:
            break
        a = choose(tree, v, stamp)
        event = env.step(a)
        if a == "W" and event != "written":
            raise RuntimeError("write failed")
        tree, stamp = observe(tree, v, a, event)
    m = env.metrics()
    if (m["stale"] or m["blocked"] or m["success"]+m["wrong"] != m["writes"]
            or m["receipt"] != m["writes"] or m["wrong"] > m["early"]):
        raise RuntimeError("execution ledger")
    m.update(n=1, multi=int(m["initial"] >= 2), verified=int(m["checks"] > 0),
             multi_ok=int(m["initial"] >= 2 and m["success"]))
    return m


def pair(x, y):
    return dict(n=1, win=int(x > y), loss=int(y > x))


def interval(strata):
    n = sum(r["n"] for r in strata)
    pos = sum(r["win"] for r in strata)
    neg = sum(r["loss"] for r in strata)
    var = sum((r["n"]*(r["win"]+r["loss"])-(r["win"]-r["loss"])**2)/(r["n"]-1)
              for r in strata)/n**2
    d = (pos-neg)/n
    half = 1.959964*sqrt(var)
    return dict(win=pos, loss=neg, tie=n-pos-neg, delta=d, ci=[d-half, d+half])


def experiment(plans, model, n=N, seed=None):
    seed = SEEDS[model] if seed is None else seed
    overall = {a: Counter() for a in plans}
    paired = {a: [] for a in plans if a != "v55"}
    groups = {}
    for j, h in enumerate(BUDGETS):
        for b in range(2):
            block = {a: Counter() for a in paired}
            stats = Counter()
            for i in range(n):
                idx = (2*j+b)*n+i
                u = lottery(seed, idx)
                scores = {}
                for a, plan in plans.items():
                    tree = draw(plan, (h, b), u)
                    m = play(World(idx, seed, model, b, h), tree)
                    overall[a].update({k: m[k] for k in FIELDS})
                    scores[a] = m["success"]
                    if a == "v55":
                        stats.update({k: m[k] for k in ("n", "success", "wrong", "multi", "multi_ok")})
                for a in paired:
                    block[a].update(pair(scores["v55"], scores[a]))
            for a in paired:
                paired[a].append(block[a])
            groups[f"{h}/{b}"] = dict(stats)
    return dict(overall=overall, groups=groups,
                paired={a: interval(cs) for a, cs in paired.items()}), paired


def run():
    if len(set(SEEDS.values())) != len(REGIMES):
        raise ValueError("seed collision")
    plans = build(graphs())
    verification = exact(plans)
    results, core = {}, []
    for m in REGIMES:
        results[m], contrasts = experiment(plans, m)
        if m in MODELS:
            core.extend(contrasts["two"])
    return dict(n=N, seeds=SEEDS, exact=verification, main=interval(core),
                solver={k: v.report for k, v in plans.items() if v.report}, results=results)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
