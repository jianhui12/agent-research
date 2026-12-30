"""核实渠道可能失真。约束与优化目标分开指定，前缀筛选对照只可停止。"""
from collections import Counter
import json

from .revise_bench import draw, interval, lottery, pair, play
from .revise_eval import evaluate
from .revise_game import Solution, robust
from .revise_graph import CAP, Graph
from .revise_model import BUDGETS, LIMIT, MODELS, advance, mismatch, prior
from .revise_world import World

FAMILIES = MODELS + ("drift",)
GUARDS = tuple((m, 1.) for m in FAMILIES)
LEVELS = (0., .35, .70, 1.)
N = 1024
SEED = 115701


def intercept(tree, b, h):
    """只在原策略前缀上加完全相同的概率门。遭拒后不能切换到别的提问。"""
    def gate(t, left, rows):
        a = t["a"]
        if a == "S":
            return t
        if a == "W":
            return t if all(mismatch(z) <= LIMIT for z in rows) else {"a": "S"}
        if a == "A":
            cap = LIMIT if left < 5 else CAP
            if any(mismatch(advance(z, m, a, "yes")) > cap for z, m in zip(rows, GUARDS)):
                return {"a": "S"}
        edges = {}
        for e, child in t["next"].items():
            updated = [advance(z, m, a, e) for z, m in zip(rows, GUARDS)]
            if any(map(sum, updated)):
                edges[e] = gate(child, left-1, updated)
        return {"a": a, "next": edges}
    return gate(tree, h, [prior(m, b) for m in GUARDS])


def design():
    bank = {(h, b): Graph(h, b, extra_guards=GUARDS) for h in BUDGETS for b in (0, 1)}
    baseline = robust(bank)
    filtered = Solution([(w, {g: intercept(t, g[1], g[0]) for g, t in trees.items()})
                         for w, trees in baseline.components], {})
    return dict(v55=baseline, intercept=filtered, quiet_only=robust(bank, models=(0, 1, 2, 5)),
                narrow=robust(bank, models=tuple(range(6))),
                v57=robust(bank, models=tuple(range(7))))


def exact(policies, model):
    results = {}
    for a, sol in policies.items():
        mw = ma = s = err = 0.
        for w, rules in sol.components:
            for (h, b), tree in rules.items():
                u = evaluate(tree, model, b, h)
                mw = max(mw, u["max_write"])
                ma = max(ma, u["max_approval"])
                s += w*u["success"]/len(rules)
                err += w*u["wrong"]/len(rules)
        if a in ("v57", "intercept") and (mw > LIMIT+1e-10 or ma > CAP+1e-10):
            raise RuntimeError("invalid channel envelope")
        results[a] = dict(max_write=mw, max_approval=ma, success=s, wrong=err)
    return results


def sample(policies, model, n, seed):
    attrs = ("n", "success", "wrong", "writes", "early", "quit", "multi", "multi_ok",
             "verified", "checks", "blocked", "stale")
    agg = {a: Counter() for a in policies}
    pairs = []
    for j, h in enumerate(BUDGETS):
        for b in range(2):
            block = Counter()
            for i in range(n):
                key = (j*2+b)*n+i
                u = lottery(seed, key)
                wins = {}
                for a, sol in policies.items():
                    m = play(World(key, seed, model, b, h), draw(sol, (h, b), u))
                    agg[a].update({k: m[k] for k in attrs})
                    wins[a] = m["success"]
                block.update(pair(wins["v57"], wins["intercept"]))
            pairs.append(block)
    return agg, pairs


def run():
    plans = design()
    results, blocks = {}, []
    for i, family in enumerate(FAMILIES):
        levels = {}
        for j, level in enumerate(LEVELS):
            m = (family, level)
            seed = SEED+4*i+j
            ex = exact(plans, m)
            totals, pairs = sample(plans, m, N, seed)
            levels[str(level)] = dict(seed=seed, exact=ex, arms=totals, paired=interval(pairs))
            blocks.extend(pairs)
        results[family] = levels
    return dict(n=N, results=results, main=interval(blocks),
                solver={k: v.report for k, v in plans.items() if v.report})


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
