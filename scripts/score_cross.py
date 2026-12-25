"""Two-step outcome and four-version enumeration on a synthetic fork."""
import argparse
from itertools import product
import json
from pathlib import Path

from dav.budget_manager import BudgetManager
from dav.graph import DependencyGraph
from dav.joint_actions import recover_successors, recovery_candidates
from dav.objective import ObjectiveConfig, TaskTarget
from dav.cross_source import CrossPlanner, _alarms, _alarm_test, _scope
from dav.exact_belief import ExactBelief
from dav.state import DAVState

CASES = list(product((False, True), ("none","pass","fail"), (.8,.97), (.75,.9), (4,6)))


def build(case):
    replay, label, p, specificity, remaining = case
    old_fail, rho = True, .90
    g = DependencyGraph()
    for v in (("H",) if replay else ()) + ("A", "B", "C", "D"):
        g.add_logical_node(v)
        g.add_version(v, intrinsic_error_prob={"H":.25, "A":.35}.get(v,.12),
                      verifier_sensitivity=.9, verifier_specificity=specificity,
                      repair_success_prob=.9, recompute_success_prob=p,
                      repair_residual_error_prob=.18, repair_cost=1,
                      recompute_cost=1, verify_cost=1, metadata={"repair_mode":"replay"})
        if v in ("B","C","D") or (v=="A" and replay):
            parent = "H@v1" if v=="A" else "A@v1"
            child = v+"@v1"
            g.record_execution("init-"+v,"compute",[parent],[child],
                               edge_metadata={(parent,child):{"propagation_prob":rho}})
    g.validate_graph()
    before = DAVState(g, BudgetManager(1+int(label!="none"),4+remaining),
                      observations={"B@v1":"fail"} if old_fail else {},
                      recovery_semantics="transactional")
    state = next(s for _,s,o,_ in recover_successors(before,"A@v1")
                 if o.transaction_status=="committed")
    state.record_verification("B@v2","fail")
    if label!="none":
        state.record_verification("C@v2",label)
    c = ObjectiveConfig(tuple(TaskTarget(v,20,30) for v in ("B","C","D")),
                        lambda_v=.25,lambda_r=.25)
    return state, c


def endpoint(root, mid, final, config):
    # One four-version table per target, enumerate all bits.
    belief = ExactBelief(final.graph, final.observations)
    cost = old = new = 0.
    for target in config.targets:
        node = target.logical_node_id
        ids = [node+"@v1"]+[s.current_version_id(node) for s in (root, mid, final)]
        axes, joint = belief.joint_probabilities(ids)
        for bits in product((0, 1), repeat=len(axes)):
            d, a, b, c = (bits[axes.index(v)] for v in ids)
            if c:
                mass = target.error_loss*float(joint[bits])
                cost += mass
                old += mass*int(d and not a)
                new += mass*int(a and not b)
    return cost, old, new


def reference(root, first, config):
    total = [0., 0., 0.]
    for p, mid, a, _ in recover_successors(root, first):
        best = endpoint(root, mid, mid, config)
        for w in recovery_candidates(mid):
            q = [0., 0., 0.]
            for m, end, b, _ in recover_successors(mid, w):
                values = endpoint(root, mid, end, config)
                for j, x in enumerate(values):
                    q[j] += m*x
                q[0] += m*config.lambda_r*b.recovery_spent
            if sum(q) < sum(best)-1e-12:
                best = q
        total[0] += p*config.lambda_r*a.recovery_spent
        for j, x in enumerate(best):
            total[j] += p*x
    return total


def evaluate(case):
    s, c = build(case)
    b = ExactBelief(s.graph, s.observations)
    obs = s.observations
    obs.pop("B@v2")
    prior = ExactBelief(s.graph, obs).marginal("B@v2")
    v = s.graph.versions["B@v2"]
    num = prior*v.verifier_sensitivity
    check = num/(num+(1-prior)*(1-v.verifier_specificity))
    error = abs(check-b.marginal("B@v2"))
    p = CrossPlanner(c, rule="protect")
    p.states = p.replays = 0
    results = []
    for u in ("A@v2", "B@v2"):
        row = p._price(s, u)
        exact = reference(s, u, c)
        residual = [abs(row[k]-x) for k,x in zip(("q","prior","fresh"), exact)]
        if max(error, *residual) > 1e-8:
            raise AssertionError((case, u, error, residual))
        fee = sum(x["prob"]*x["first_fee"] for x in row["branches"])
        test = _alarm_test(s, b, _alarms(s), _scope(s, u), fee)
        results.append(dict(source=u, exact=exact, residual=residual, test=test,
                            wide_after_commit=any(x["status"]=="committed" and x["width"]>=2
                                                  for x in row["branches"])))
    return dict(case=case, results=results, error=error, posterior=check)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as f:
        for case in CASES:
            print(json.dumps(evaluate(case), allow_nan=False), file=f, flush=True)
    print("GRID_OK", len(CASES))
