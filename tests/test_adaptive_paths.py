import math
from pathlib import Path
from runpy import run_path

import pytest

from dav.adaptive_paths import PathPlanner
from dav.joint_actions import recover_successors, recovery_candidates
from dav.recovery_risk import _operation_template
from dav.rollback_menu import RollbackMenu

from dav.graph import DependencyGraph
from dav.budget_manager import BudgetManager
from dav.state import DAVState
from dav.objective import ObjectiveConfig, TaskTarget
from dav.joint_planner import JointPlanner


def two_outputs():
    graph = DependencyGraph()
    for v, p, cost, prob in [("A", .8, 1, .5), ("B", .2, 2, 1.)]:
        graph.add_logical_node(v)
        graph.add_version(v, intrinsic_error_prob=p, verifier_sensitivity=1.,
                          verifier_specificity=1., verify_cost=1, repair_cost=cost,
                          repair_success_prob=prob, repair_residual_error_prob=0.)
    state = DAVState(graph, BudgetManager(1, 3), recovery_semantics="transactional")
    return state, ObjectiveConfig(tuple(TaskTarget(v, 20, 30) for v in ("A", "B")),
                                  lambda_v=.25, lambda_r=.25)


build = run_path(str(Path(__file__).parents[1]/"scripts"/"compare_sources.py"))["build"]


@pytest.mark.parametrize("mode,q", [("commit", 10.425), ("blind", 8.675), ("adaptive", 8.6)])
def test_hand_example_no_double_charge(mode, q):
    state,c = two_outputs()
    d = PathPlanner(c, mode=mode).decide(state)
    e = d.paths
    assert e["q_verify"] == pytest.approx(8.6)
    assert e["q_recover"] == pytest.approx(q)
    assert e["commit_value"] == pytest.approx(.35)
    assert e["pc"] == .5 and e["spent"] == 1
    assert e["rollback_value"] == pytest.approx({"commit":20., "blind":16.5,
                                                 "adaptive":16.35}[mode])
    assert d.action_kind == "verify" and not state.observations
    assert state.budgets.recovery_remaining == 3 and not state.recovery_results
    if mode=="adaptive":
        oracle = JointPlanner(c, verification_depth=1, recovery_depth=2).decide(state)
        assert oracle.expected_total == pytest.approx(8.6)
        assert e["rollback_paths"][0][-1]=="verify"
        assert e["rollback_check_gain"] == pytest.approx(.075)


@pytest.mark.parametrize("shape,budget", [("diamond",8), ("diamond",4), ("fork",8)])
def test_conditional_menu_matches_enumeration_on_each_rollback(shape,budget):
    state,c = build((shape,.30,budget,"mixed"))
    p = PathPlanner(c)
    p.states = p.replays = 0
    ops = [_operation_template(state,v,4096) for v in recovery_candidates(state)]
    book = RollbackMenu(p,state,ops)
    seen = 0
    for _,child,out,_ in recover_successors(state,"D0@v1"):
        if out.transaction_status != "rolled_back":
            continue
        seen += 1
        prices = list(book.prices(child.budgets.recovery_remaining,child.recovery_results))
        assert "D0@v1" not in [v for v,_,_ in prices]
        for v in recovery_candidates(child):
            paths = list(recover_successors(child, v))
            commit = math.fsum(m for m,_,o,_ in paths if o.transaction_status=="committed")
            spent = math.fsum(m*o.recovery_spent for m,_,o,_ in paths)
            found = [(a,b) for u,a,b in prices if u==v]
            if commit:
                assert found[0] == pytest.approx((commit,spent))
            else:
                assert not found
        loss = p._loss(child,p._belief(child.graph,child.observations))
        exact = JointPlanner(c, verification_depth=0, recovery_depth=1).decide(child)
        assert book.best(prices,child.observations,loss)[0] == pytest.approx(exact.expected_total)
    assert seen >= 3


def test_rollback_cache_is_local_and_conditioned():
    s,c = two_outputs()
    p = PathPlanner(c)
    _,child,_,_ = next(t for t in recover_successors(s,"A@v1")
                        if t[2].transaction_status=="rolled_back")
    p.decide(child)
    assert p.decide(s).paths["q_recover"] == pytest.approx(8.6)
    with pytest.raises(ValueError):
        PathPlanner(c,mode="invalid")
