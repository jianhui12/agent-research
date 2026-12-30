"""对连续变更率生成上、下界，再在独立客户上测试批准后新需求。"""
from collections import Counter
from fractions import Fraction
import json

from .revise_bench import draw, interval, lottery, pair, play
from .revise_game import Solution, robust
from .revise_graph import CAP, Graph
from .revise_live import MovingWorld
from .revise_model import BUDGETS, LIMIT, MODELS, advance, mismatch, prior
from .revise_poly import bounds, elevate, probability, value

ANCHORS = (0., .45, .85, .99999, 1.)
RATES = (.10, .45, .85)
PER_GROUP = 2048
SEED = 115601


def certify_tree(tree, m, b):
    """计算所有潜在配送变更前缀上的风险，省略与隐状态无关的公共因子。"""
    max_w = max_a = 0.

    def visit(node, z, amendments):
        nonlocal max_w, max_a
        if node["a"] == "W":
            max_w = max(max_w, mismatch(z))
        elif node["a"] == "A":
            max_a = max(max_a, mismatch(advance(z, m, "A", "yes")))
        for e, sub in node.get("next", {}).items():
            if e == "amend" and amendments >= 2:
                raise ValueError("impossible third amendment")
            r = advance(z, m, node["a"], "yes" if e == "amend" else e)
            if sum(r):
                visit(sub, r, amendments+int(e == "amend"))

    visit(tree, prior(m, b), 0)
    if max_w > LIMIT+1e-10 or max_a > CAP+1e-10:
        raise RuntimeError("uncertified prefix")
    return max_w, max_a


def analyze(plan, degree=max(BUDGETS)):
    report = {}
    total_weight = sum(Fraction(w) for w, _ in plan.components)
    for m in MODELS:
        mw = ma = 0.
        curve = [Fraction(0)]*(degree+1)
        for w, rules in plan.components:
            weight = Fraction(w)/total_weight/len(rules)
            for (h, b), t in rules.items():
                u, v = certify_tree(t, m, b)
                mw, ma = max(u, mw), max(v, ma)
                cs = probability(t, m, b, h, exact=True)
                for j, x in enumerate(elevate(cs, degree, exact=True)):
                    curve[j] += weight*x
        lo, hi = bounds(curve, depth=8)
        report[m] = dict(lo=lo, hi=hi, max_write=mw, max_approval=ma,
                         curve=list(map(float, curve)), at=[value(curve, r) for r in RATES])
    return report


def stop_amend(tree):
    if "next" not in tree:
        return tree
    return {"a": tree["a"], "next": {e: stop_amend(t) for e, t in tree["next"].items()
                                      if e != "amend"}}


def design(bank, anchors=ANCHORS):
    pool = {}
    audit = {}
    for rate in anchors:
        sol = robust(bank, rate=rate)
        curves = analyze(sol)
        for i, m in enumerate(MODELS):
            check = value(curves[m]["curve"], rate)
            if abs(check-sol.report["success"][i]) > 1e-9:
                raise RuntimeError("success polynomial differs from optimized model")
        pool[rate] = sol
        audit[rate] = dict(solver=sol.report, curves=curves,
                           guarantee=min(x["lo"] for x in curves.values()))
    # 先最大化证实的下界，再比较三档变更率下的期望成功，最后按锚点顺序。
    def rank(rate):
        return (audit[rate]["guarantee"], sum(sum(x["at"]) for x in
                audit[rate]["curves"].values()))
    pick = max(anchors, key=rank)
    low = audit[pick]["guarantee"]
    high = min(x["solver"]["upper"] for x in audit.values())
    if low > high+1e-8:
        raise RuntimeError("invalid semi-infinite bounds")
    chosen = pool[pick]
    disabled = Solution([(w, {g: stop_amend(t) for g, t in rules.items()})
                         for w, rules in chosen.components], {})
    return dict(v56=chosen, reactive=pool[0.], middle=pool[.45], freeze=disabled), dict(
        pick=pick, lower=low, upper=high, gap=high-low, candidates=audit)


def sample(policies, model, rate, seed, n):
    fields = ("n", "success", "writes", "wrong", "early", "quit", "stale", "blocked",
              "checks", "multi", "multi_ok", "amended", "double", "amended_ok",
              "double_ok", "after_yes", "steps")
    totals = {a: Counter() for a in policies}
    blocks = []
    for j, h in enumerate(BUDGETS):
        for b in range(2):
            block = Counter()
            for i in range(n):
                idx = (2*j+b)*n+i
                u = lottery(seed, idx)
                s = {}
                for a, p in policies.items():
                    t = draw(p, (h, b), u)
                    m = play(MovingWorld(idx, seed, model, b, h, rate), t)
                    totals[a].update({k: m[k] for k in fields})
                    s[a] = m
                if (s["freeze"]["success"]+s["v56"]["amended_ok"] != s["v56"]["success"]
                        or s["freeze"]["amended"] != s["v56"]["amended"]):
                    raise RuntimeError("incorrect post-approval attribution")
                block.update(pair(s["v56"]["success"], s["reactive"]["success"]))
            blocks.append(block)
    return totals, blocks


def run():
    bank = {(h, b): Graph(h, b, moving=True) for h in BUDGETS for b in (0, 1)}
    plans, certificate = design(bank)
    rows, combined = {}, []
    for i, r in enumerate(RATES):
        batch = {}
        blocks = []
        for j, m in enumerate(MODELS):
            seed = SEED+3*i+j
            arms, pairs = sample(plans, m, r, seed, PER_GROUP)
            batch[m] = dict(arms=arms, seed=seed, paired=interval(pairs))
            blocks.extend(pairs)
        rows[str(r)] = dict(groups=batch, paired=interval(blocks))
        combined.extend(blocks)
    return dict(n=PER_GROUP, certificate=certificate, results=rows, aggregate=interval(combined))


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
