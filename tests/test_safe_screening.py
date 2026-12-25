"""Adversarial cases for gain accounting, ties and rolling budget certificates."""
from itertools import product
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import pytest

from dav.budget_manager import BudgetManager
from dav.joint_loss_distribution import JointLossDistribution, LossPair
from dav.safe_screening import (_law, envelope, fail_interval, make_policy, ScreenedPlanner,
                                VARIANTS)
from dav.screening_sim import Oracle, audit
from dav.state import DAVState


build = run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


def instance(replay, vbudget=3, rbudget=4):
    before, _, c = build((replay, True, "none", .8, .9))
    s = DAVState(before.graph, BudgetManager(vbudget, rbudget),
                 observations=before.observations, recovery_semantics="transactional")
    return s, c


def test_disjoint_continuations_and_tie():
    row = {None: (0.,0.,0.), "u": (0.,-1.,1.)}
    b = envelope("v", 0., row)
    assert b.upper == 1. and b.lower == 0.
    assert max(r[2] for r in row.values()) + max(r[0]-r[1] for r in row.values()) == 2.
    assert envelope("v", 1., row).upper == 0.


def test_do_not_scale_commit_twice():
    # Success Delta=+/-1 equiprobably. Rollback with probability 1/2.
    dist = JointLossDistribution(tuple(LossPair(i,j,.25) for i,j in product((0.,1.), repeat=2)))
    risk = SimpleNamespace(distribution=dist, p_commit=.5)
    bounds = fail_interval(_law(risk, False), {None:.5}, .5, 0., 0., 1., 1., .5)
    assert bounds == pytest.approx((-.25,.25))
    assert bounds[1] > .15 > .5*bounds[1]
    old = fail_interval(_law(risk, True), {1.:.5}, .5, 0., 0., 1., 1., .5)
    assert old == pytest.approx((.25,.25))


@pytest.mark.parametrize("replay,sen,spe", list(product((True,False), (0.,.1,.9,1.), (0.,.1,.9,1.))))
def test_every_menu_and_all_budgets(replay, sen, spe):
    state, c = instance(replay)
    # Keep the instrument that generated the existing evidence unchanged.
    for v, a in state.graph.versions.items():
        if v not in state.observations:
            a.verifier_sensitivity, a.verifier_specificity = sen, spe
    oracle = Oracle(c, state)
    intervals = {}
    for mode in VARIANTS:
        policy = make_policy(c, mode, 31)
        d = policy.decide(state)
        regret, n = audit(oracle, d, policy.probes, policy.certificate)
        assert n == len(oracle.values)*(len(oracle.direct)-1)
        if VARIANTS[mode][1] is None:
            assert d.selected_plan == oracle.result.selected_plan
            assert regret < 1e-9
        else:
            assert len(policy.expanded) <= VARIANTS[mode][1]
        intervals[mode] = {p.version:p for p in policy.probes}
    for v, p in intervals["mass"].items():
        t = intervals["strata"][v]
        assert p.lower <= t.lower+1e-8 and p.upper >= t.upper-1e-8
    previous = float("inf")
    for b in range(len(oracle.values)+1):
        pol = ScreenedPlanner(c, batches=b)
        d = pol.decide(state)
        reg, _ = audit(oracle, d, pol.probes, pol.certificate)
        assert reg <= previous+1e-8 and len(pol.expanded) <= b
        previous = reg


@pytest.mark.parametrize("v,r", [(0,0),(0,4),(3,0)])
def test_empty_budgets(v, r):
    state, c = instance(True, v, r)
    oracle = Oracle(c, state)
    pol = ScreenedPlanner(c)
    assert pol.decide(state).selected_plan == oracle.result.selected_plan
    assert not pol.probes
    with pytest.raises(ValueError):
        ScreenedPlanner(c, batches=-1)
