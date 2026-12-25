"""Deterministic V1R2 attribution study. Run with PYTHONPATH=src."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import perf_counter

from dav.budget_manager import BudgetManager
from dav.graph import DependencyGraph
from dav.joint_actions import recovery_candidates, verify_successors
from dav.joint_planner import JointPlanner
from dav.joint_recheck import RecheckPlanner
from dav.objective import ObjectiveConfig, TaskTarget
from dav.policy import feasible_candidates
from dav.risk_joint_planner import RiskJointPlanner
from dav.state import DAVState

SHAPES = {"diamond": ((), (0,), (0,), (1, 2)),
          "fork": ((), (0,), (1,), (1,))}
CASES = list(product(SHAPES, (.12, .30), (4, 8), ("none", "fail", "mixed", "both")))
MODES = ("same_new", "same_all", "free_new", "free_all")


def build(case):
    shape, prior, budget, history = case
    g = DependencyGraph()
    for i in range(4):
        node = f"D{i}"
        g.add_logical_node(node)
        g.add_version(node, intrinsic_error_prob=prior, verifier_sensitivity=.9,
                      verifier_specificity=.9, repair_success_prob=.9,
                      recompute_success_prob=.95, repair_residual_error_prob=.05,
                      repair_cost=1, recompute_cost=1, verify_cost=1,
                      metadata={"repair_mode": "replay"} if i else {})
    for i, parents in enumerate(SHAPES[shape]):
        if parents:
            vs = [f"D{j}@v1" for j in parents]
            w = f"D{i}@v1"
            g.record_execution(f"init-{i}", "compute", vs, [w],
                               edge_metadata={(v, w): {"propagation_prob": .75} for v in vs})
    g.validate_graph()
    obs = {} if history == "none" else {"D3@v1": "fail"}
    if history in ("mixed", "both"):
        obs["D2@v1"] = "pass" if history == "mixed" else "fail"
    state = DAVState(g, BudgetManager(1, budget), observations=obs,
                     recovery_semantics="transactional")
    targets = (3,) if shape == "diamond" else (2, 3)
    return state, ObjectiveConfig(tuple(TaskTarget(f"D{i}", 20, 30) for i in targets),
                                  lambda_v=.25, lambda_r=.25)


def values(planner, root, child, source):
    """All four continuations share the same post-commit transition tree."""
    retry = child.current_version_id(root.graph.versions[source].node_id)
    targets = {child.current_version_id(t.logical_node_id) for t in planner.config.targets}
    cache = {}

    def terminal(s, belief):
        loss = planner._loss(s, belief)
        options = {v: planner._terminal_recovery(s, v, cache, loss)
                   for v in recovery_candidates(s)}
        return {"same": min(loss, options.get(retry, loss)),
                "free": min([loss, *options.values()])}

    b = planner._belief(child.graph, child.observations)
    blind = terminal(child, b)
    out = {m: blind[m.split("_")[0]] for m in MODES}
    for v in feasible_candidates(child):
        checks = [(p, terminal(s, planner._belief(s.graph, s.observations)))
                  for p, s, _ in verify_successors(child, v, b)]
        for m in MODES:
            sources, scope = m.split("_")
            if scope == "new" and (v not in targets or v in root.graph.versions):
                continue
            val = planner.config.lambda_v * child.graph.versions[v].verify_cost
            val += planner._mean([(p, q[sources]) for p, q in checks])
            out[m] = min(out[m], val)
    return out


def key(d):
    return d.action_kind + "/" + (d.version_id or "")


def compare(case):
    s, c = build(case)
    solver = JointPlanner(c, verification_depth=1, recovery_depth=2)
    start = perf_counter()
    ref = solver.decide(s)
    elapsed = perf_counter()-start
    q = {e.action.kind + "/" + e.action.version_id: e.expected_total for e in ref.ranking}
    q["stop/"] = ref.baseline_cost
    tables = {m: dict(q) for m in MODES}
    for v in recovery_candidates(s):
        branches = {m: [] for m in MODES}
        for mass, child, outcome in solver._branches(s, v):
            if outcome.transaction_status == "committed":
                cont = values(solver, s, child, v)
            else:
                unrestricted = solver._solve(child, 1, 1)[-1]
                cont = dict.fromkeys(MODES, unrestricted)
            for m in MODES:
                branches[m].append((mass, c.lambda_r*outcome.recovery_spent+cont[m]))
        for m in MODES:
            tables[m]["recover/"+v] = solver._mean(branches[m])
    if any(abs(q[k]-tables["free_all"][k]) > 1e-8 for k in q):
        raise AssertionError("independent root reconstruction disagrees with V1R2")
    result = dict(case=case, oracle=q, optimum=ref.expected_total, seconds=elapsed,
                  states=ref.search_states, replays=ref.recovery_replays, ref=key(ref))
    for m, tab in tables.items():
        act = min(tab, key=lambda k: (round(tab[k], 11), k!="stop/", k))
        result[m] = dict(action=act, gap=tab[act]-ref.expected_total,
                         regret=q[act]-ref.expected_total)
    for name, policy in (("z", RiskJointPlanner(c, method="adaptive", parameter=0.)),
                         ("v097", RecheckPlanner(c))):
        start = perf_counter()
        d = policy.decide(s)
        result[name] = dict(action=key(d), regret=q[key(d)]-ref.expected_total,
                            seconds=perf_counter()-start, replays=d.recovery_replays)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as f:
        for case in (CASES[::16] if args.smoke else CASES):
            print(json.dumps(compare(case), allow_nan=False), file=f, flush=True)
            print(case, flush=True)
