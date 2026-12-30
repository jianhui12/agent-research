"""按未修订审批路径合并风险检验，在可行集中选择成功数最大的计划。"""
from collections import Counter
from dataclasses import dataclass

from .commit_fit import DEV, N_DEV, cells, episode, fit, name, samples
from .commit_plan import base_plans, best, estimate, words
from .commit_risk import inflate, upper

CAL, N_CAL = 115201, 32768
LIMIT, DELTA = .10, .05


def signature(w):
    # Q 表示在最后一次补项机会以 probe 代替 fill，与完整后的 P 分开。
    if not w.endswith("A"):
        return None
    return (w.startswith("Q"), w.count("P"), w.count("A"))


def representatives(g):
    out = {}
    for w in words(g[1]):
        if signature(w):
            out.setdefault(signature(w), w)
    return out


def last_slot(seed, n, calibrating=False):
    """先按相同的最后机会选人。即便补项失败，也留在比较分母中。"""
    options = ("QA",) if calibrating else ("", "A", "Q", "QA")
    rows = {g: {w: Counter() for w in options} for g in cells() if g[1] == 3}
    for args in samples(seed, n):
        g, _ = episode(args, {}, entry=True)
        if g is None:
            continue
        for w, row in rows[g].items():
            fused = (g,) if w.startswith("Q") else ()
            tag, m = episode(args, {g: w.lstrip("Q")}, fused=fused, entry=True)
            if tag != g:
                raise RuntimeError("different pre-intervention population")
            row.update(m)
            row["n"] += 1
    return rows


def develop(seed=DEV, n=N_DEV):
    rows, _ = fit(seed, n)
    for g, rs in rows.items():
        seen = {}
        for w, row in rs.items():
            key = signature(w)
            if key:
                x = (row["direct"], row["wrong"])
                if seen.setdefault(key, x) != x:
                    raise RuntimeError("order-dependent uncorrected path")
    return rows, last_slot(seed, n)


def certify(seed=CAL, n=N_CAL):
    reps = {g: representatives(g) for g in cells()}
    subset = {g: set(mapping.values()) for g, mapping in reps.items()}
    cal, _ = fit(seed, n, subset)
    extra = last_slot(seed, n, True)
    m = sum(map(len, reps.values())) + len(extra)
    cert = {}
    for g, mapping in reps.items():
        pool = {key: cal[g][w] for key, w in mapping.items()}
        if g in extra:
            pool[signature("QA")] = extra[g]["QA"]
        cert[g] = {key: (row["wrong"], row["direct"],
                         upper(row["wrong"], row["direct"], DELTA/m))
                   for key, row in pool.items()}
    return cert


def bound(cert, g, w):
    return cert[g][signature(w)][2] if signature(w) else 0.


@dataclass
class Rule:
    table: dict
    fused: set
    renew: bool

    def word(self, g):
        return ("Q" if g in self.fused else "") + self.table[g]


ARMS = ("now", "once", "v50", "v51", "fixed_cert", "no_fusion", "empirical",
        "v52", "freeze", "odds2", "no_pause")


def select(dev, extra, cert):
    plans = {a: Rule({}, set(), a != "freeze") for a in ARMS}
    for g, rows in dev.items():
        picks = base_plans(g, rows)
        full = extra.get(g, rows)

        def ok(w):
            return bound(cert, g, w) <= LIMIT

        # 固定复核基线也可走只在改口后重签的保底路径。
        picks["fixed_cert"] = best(rows, lambda w: w in ("", "A", "P", "PA") and ok(w))
        picks["no_fusion"] = best(rows, ok)
        picks["v52"] = best(full, ok)
        picks["freeze"] = picks["v52"]
        picks["no_pause"] = best(full, lambda w: "AP" not in w and ok(w))
        picks["odds2"] = best(full, lambda w: inflate(bound(cert, g, w)) <= LIMIT)
        picks["empirical"] = best(
            full, lambda w: not signature(w) or estimate(full[w]) <= LIMIT)
        for a, w in picks.items():
            plans[a].table[g] = w.lstrip("Q")
            if w.startswith("Q"):
                plans[a].fused.add(g)
    return plans


def decisions(dev, extra, cert, plans):
    out = {}
    for g, rows in dev.items():
        rs = extra.get(g, rows)
        w = plans["v52"].word(g)
        k, n, u = cert[g][signature(w)] if signature(w) else (0, 0, 0.)
        out[name(g)] = dict(plans={a: p.word(g) for a, p in plans.items()},
                            dev=rs[w]["n"], k=k, n=n, upper=u,
                            structural=not bool(signature(w)))
    return out
