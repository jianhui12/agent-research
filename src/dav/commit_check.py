"""锁定正式发布的策略表，以独立运行循环复核归因及答复相关性的影响。"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from .commit_bench import ARMS, N_TEST, TEST, contrast
from .commit_cert import Rule
from .commit_fit import HORIZONS, cells, name, samples
from .commit_plan import Policy
from .commit_world import World

FRESH = 115221
FOCUS = ("once", "v51", "fixed_cert", "no_fusion", "v52", "no_pause")


class Separate(World):
    """复核不再重用补项的退出和答复键，其他随机键和所有参数固定。"""
    _asking = False

    def _transition(self, action, ticket):
        self._asking = action == "probe"
        return super()._transition(action, ticket)

    def _draw(self, channel, occurrence=0, field=0):
        if self._asking and channel in ("answer", "quit_question"):
            channel = "separate_" + channel
        return super()._draw(channel, occurrence, field)


def restore(decisions, arm):
    table, fused = {}, set()
    for g in cells():
        word = decisions[name(g)]["plans"][arm]
        table[g] = word.lstrip("Q")
        if word.startswith("Q"):
            fused.add(g)
    return Rule(table, fused, arm != "freeze")


def run_one(model, args, rule):
    env = model(*args)
    agent = Policy(args[-1], rule.table, rule.renew, rule.fused)
    approved = offers = 0
    stage = None
    q = False
    while not env.view()["done"]:
        before = env.view()
        a = agent.choose(before)
        q |= a == "probe" and None in before["values"]
        e = env.step(a)
        agent.observe(before, a, e)
        offers += int(a == "offer")
        if e == "changed":
            stage = "after_yes" if approved else "on_offer" if offers else "before_offer"
        approved += int(e == "approved")
    m = env.metrics()
    s = m["success"]
    recovered = m["changed"]*s
    if m["blocked"] or m["stale"] or approved != m["approvals"]:
        raise RuntimeError("authorization mismatch")
    out = Counter(n=1, success=s, wrong=m["wrong"], writes=m["writes"], early=m["early"],
                  recovered=recovered, direct=(1-m["changed"])*m["writes"],
                  q=int(q), q_ok=int(q)*s, changed=m["changed"],
                  same_repeat=int(approved > 1 and not m["changed"]),
                  yes_revised=int(stage == "after_yes"))
    for t in ("before_offer", "on_offer", "after_yes"):
        out[t] = int(stage == t)*s
    return out


def compare(seed, regime, n, rules, model, paired=False):
    agg = {a: Counter() for a in rules}
    paired_counts = {a: {h: Counter() for h in HORIZONS} for a in rules if a != "v52"}
    for args in samples(seed, n, regime):
        obs = {}
        for a, rule in rules.items():
            obs[a] = run_one(model, args, rule)
            agg[a].update(obs[a])
        if paired:
            for a, groups in paired_counts.items():
                d = obs["v52"]["success"]-obs[a]["success"]
                groups[args[-1]].update(n=1, win=int(d > 0), loss=int(d < 0))
    result = dict(arms=agg)
    if paired:
        result["paired"] = {a: contrast(list(gs.values())) for a, gs in paired_counts.items()}
    return result


def main():
    source = Path("docs/commit/bench52.json").read_bytes()
    bench = json.loads(source)
    if TEST != bench["seeds"] or N_TEST != bench["per_horizon"] or FRESH in TEST.values():
        raise ValueError("split mismatch")
    rules = {a: restore(bench["decisions"], a) for a in ARMS}
    audit = {}
    for regime, seed in TEST.items():
        rows = compare(seed, regime, N_TEST, rules, World)["arms"]
        for a, r in rows.items():
            actual = bench["regimes"][regime]["overall"][a]
            if any(actual[k] != r[k] for k in set(actual) & set(r)):
                raise ValueError(f"inconsistent cell {regime}/{a}")
            if r["recovered"] != r["before_offer"] + r["on_offer"] + r["after_yes"]:
                raise ValueError("unassigned revision")
        audit[regime] = {a: {k: r[k] for k in ("before_offer", "on_offer", "after_yes",
                            "same_repeat", "yes_revised", "q", "q_ok")} for a, r in rows.items()
                         if a in ("v51", "v52", "no_pause", "empirical")}
    locked = {a: rules[a] for a in FOCUS}
    pairs = {k: compare(FRESH, "standard", N_TEST, locked, model, paired=True)
             for k, model in [("shared", World), ("separate", Separate)]}
    return dict(bench_sha256=sha256(source).hexdigest(), attribution=audit,
                fresh=FRESH, per_horizon=N_TEST, sensitivity=pairs)


if __name__ == "__main__":
    print(json.dumps(main(), sort_keys=True, separators=(",", ":")))
