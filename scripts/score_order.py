"""Keep the reference grid and the order-specific diagnostics separate."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from compare_sources import (CASES, build, key, BudgetManager, DependencyGraph,
                             DAVState, TaskTarget, ObjectiveConfig, JointPlanner)
from dav.boundary_search import BoundaryPlanner
from dav.recovery_order import OrderPlanner


def chain(prior, budget, wide):
    g = DependencyGraph()
    for v, p in [("A", prior), ("B", .10), ("C", .80), ("E", .10)]:
        if v == "E" and not wide:
            continue
        g.add_logical_node(v)
        g.add_version(v, intrinsic_error_prob=p, verifier_sensitivity=.9,
                      verifier_specificity=.9, repair_success_prob=.9,
                      recompute_success_prob=.95, repair_residual_error_prob=.05,
                      repair_cost=1, recompute_cost=1, verify_cost=1,
                      metadata={"repair_mode": "replay"} if v in ("B", "E") else {})
        if v in ("B", "E"):
            w = v+"@v1"
            g.record_execution("init-"+v, "compute", ["A@v1"], [w],
                               edge_metadata={("A@v1", w): {"propagation_prob": .75}})
    g.validate_graph()
    s = DAVState(g, BudgetManager(0, budget), observations={"B@v1":"fail"},
                 recovery_semantics="transactional")
    c = ObjectiveConfig(tuple(TaskTarget(v, 20, 30) for v in ("B", "C")),
                        lambda_v=.25, lambda_r=.25)
    return s, c


def reference(case):
    s, c = chain(*case)
    d = JointPlanner(c, verification_depth=0, recovery_depth=2).decide(s)
    costs = {"recover/"+e.action.version_id:e.expected_total for e in d.ranking}
    costs["stop/"] = d.baseline_cost
    return dict(case=["order", *case], oracle=costs, optimum=d.expected_total)


def evaluate(ref):
    special = ref["case"][0] == "order"
    s, c = chain(*ref["case"][1:]) if special else build(ref["case"])
    q = ref["oracle"]
    result = dict(case=ref["case"], oracle=q, optimum=ref["optimum"])
    for mode in ("old", "tail", "leaf", "up", "joint", "safe"):
        p = BoundaryPlanner(c) if mode=="old" else OrderPlanner(c, variant=mode)
        start = perf_counter()
        d = p.decide(s)
        elapsed = perf_counter()-start
        e = getattr(d, "boundary", None)
        if d.expected_total < q[key(d)] - 1e-8:
            raise AssertionError("estimate better than unrestricted exact continuation")
        if e and "options" in e:
            for v, cost, _, _ in e["options"]:
                if cost < q["verify/"+v] - 1e-8:
                    raise AssertionError("check beats oracle")
        result[mode] = dict(action=key(d), regret=q[key(d)]-ref["optimum"],
                            estimate=d.expected_total, seconds=elapsed,
                            replays=d.recovery_replays, boundary=e)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    refs = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if [tuple(r["case"]) for r in refs] != CASES:
        raise ValueError("mismatched V1R2 states")
    refs.extend(reference(case) for case in product((.35,.60),(2,3,4,5),(False,True)))
    with args.output.open("x", encoding="utf-8") as f:
        for ref in refs:
            print(json.dumps(evaluate(ref), allow_nan=False), file=f, flush=True)
