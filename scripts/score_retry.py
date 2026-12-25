"""Independent Bernoulli calculation for a three-generation synthetic fork."""
import argparse
from itertools import product
import json
from pathlib import Path

from dav.budget_manager import BudgetManager
from dav.graph import DependencyGraph
from dav.joint_actions import recover_successors
from dav.objective import ObjectiveConfig, TaskTarget
from dav.recovery_risk import _conditional_risk, _operation_template
from dav.retry_preservation import RetryPlanner, _loss_at_risk
from dav.state import DAVState

CASES = list(product((False, True), (False, True), ("none","pass","fail"),
                     (.80,.97), (.55,.90)))


def build(case):
    replay, old_fail, label, p, rho = case
    g = DependencyGraph()
    for v in (("H",) if replay else ()) + ("A", "B", "C", "D"):
        g.add_logical_node(v)
        g.add_version(v, intrinsic_error_prob={"H":.25, "A":.35}.get(v,.12),
                      verifier_sensitivity=.9, verifier_specificity=.9,
                      repair_success_prob=.9, recompute_success_prob=p,
                      repair_residual_error_prob=.18, repair_cost=1,
                      recompute_cost=1, verify_cost=1, metadata={"repair_mode":"replay"})
        if v in ("B","C","D") or (v=="A" and replay):
            parent = "H@v1" if v=="A" else "A@v1"
            child = v+"@v1"
            g.record_execution("init-"+v,"compute",[parent],[child],
                               edge_metadata={(parent,child):{"propagation_prob":rho}})
    g.validate_graph()
    before = DAVState(g, BudgetManager(1+int(label!="none"),8),
                      observations={"B@v1":"fail"} if old_fail else {},
                      recovery_semantics="transactional")
    state = next(s for _,s,o,_ in recover_successors(before,"A@v1")
                 if o.transaction_status=="committed")
    state.record_verification("B@v2","fail")
    if label!="none":
        state.record_verification("C@v2",label)
    c = ObjectiveConfig(tuple(TaskTarget(v,20,30) for v in ("B","C","D")),
                        lambda_v=.25,lambda_r=.25)
    return before, state, c


def bernoulli(x, p):
    return p if x else 1.-p


def evidence(p, label):
    if label=="none":
        return 1., p
    pos = .9 if label=="fail" else .1
    mass = p*pos + (1.-p)*(1.-pos)
    return mass, p*pos/mass


def reference(case, v, pc, spend):
    # Sum over the common cause and three generations of the source. Given
    # them, terminal errors and verifier likelihoods factor by generation.
    replay, old_fail, label, _, rho = case
    mass = before = after = damage = undo = 0.
    for h, x, y, z in product((0,1), repeat=4):
        a = .35+.65*rho*h if replay else .35
        fresh = a if replay else .18
        w = bernoulli(h,.25)*bernoulli(x,a)*bernoulli(y,fresh)*bernoulli(z,fresh)
        leaf = lambda bit: .12+.88*rho*bit
        b0, b1 = [], []
        for node in ("B","C","D"):
            m0, p0 = evidence(leaf(x),"fail" if old_fail and node=="B" else "none")
            m1, p1 = evidence(leaf(y),{"B":"fail","C":label}.get(node,"none"))
            w *= m0*m1
            b0.append(p0)
            b1.append(p1)
        mass += w
        for node, old, current in zip(("B","C","D"),b0,b1):
            before += w*current
            if v=="A" or v==node:
                new = leaf(z if v=="A" else y)
                after += w*new
                damage += w*(1.-current)*new
                undo += w*old*(1.-current)*new
            else:
                after += w*current
    return [20*((1.-pc)*before+pc*after)/mass+.25*spend,
            20*pc*damage/mass, 20*pc*undo/mass]


def evaluate(case):
    _, s, c = build(case)
    p = RetryPlanner(c)
    p.states = p.replays = 0
    result = {}
    for node in ("A","B","C","D"):
        v = node+"@v2"
        op = _operation_template(s,v,4096)
        risk = _conditional_risk(s,op,c,18)
        prices = _loss_at_risk(p,s,op)
        estimate = [risk.expected_total] + [
            sum(x[k]*x["weight"] for x in prices) for k in ("lost_correct","lost_correction")]
        branches = list(recover_successors(s,v))
        pc = sum(m for m,_,o,_ in branches if o.transaction_status=="committed")
        spend = sum(m*o.recovery_spent for m,_,o,_ in branches)
        exact = reference(case,node,pc,spend)
        residual = max(abs(x-y) for x,y in zip(estimate,exact))
        if residual > 1e-8:
            raise AssertionError((case,node,estimate,exact))
        result[node] = dict(estimate=estimate, exact=exact, residual=residual)
    decision = p.decide(s)
    return dict(case=case, candidates=result, action=decision.version_id,
                retry=getattr(decision,"retry",None))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x",encoding="utf-8") as f:
        for case in CASES:
            print(json.dumps(evaluate(case),allow_nan=False),file=f,flush=True)
