import pytest

from dav.exact_belief import ExactLimitExceeded
from dav.joint_actions import recover_successors
from dav.joint_planner import JointPlanner
from dav.recovery_risk import estimate_recovery_risk
from dav.scenarios import ScenarioConfig, make_scenario


def setup(**kwargs):
    return make_scenario("fanout", ScenarioConfig(recovery_semantics="transactional",
                                                 **kwargs))


def test_terminal_repair_has_analytic_distribution_and_cost():
    s, cfg = setup(intrinsic_error=.2, propagation=0, repair_success=.8, residual_error=.1)
    s.record_verification("D4@v1", "pass")
    old = .2*.1/(.2*.1+.8*.9)
    r = estimate_recovery_risk(s, "D4@v1", cfg)
    assert r.p_commit == pytest.approx(.8)
    assert r.distribution.p_harm == pytest.approx(.8*(1-old)*.1)
    assert r.p_harm_given_commit == pytest.approx((1-old)*.1)
    assert r.distribution.p_improve == pytest.approx(.8*old*.9)
    assert r.distribution.expected_degradation == pytest.approx(20*.8*(1-old)*.1)
    assert r.expected_recovery_cost == 1
    assert r.expected_gain == pytest.approx(20*.8*(old-.1)-.25)
    assert s.budgets.recovery_remaining == 4
    assert len(s.graph.versions) == 7
    assert s.recovery_results == {}


def test_rollback_spending_and_repeat_conditioning():
    s, cfg = setup(recovery_budget=10, repair_success=.7, recompute_success=.9)
    failed = next(child for _, child, o, _ in recover_successors(s, "D0@v1")
                  if o.events[0].outcome == "failed")
    r = estimate_recovery_risk(failed, "D0@v1", cfg)
    assert r.p_commit == 0 and r.p_harm_given_commit is None
    assert r.expected_recovery_cost == 1
    assert r.distribution.p_harm == r.distribution.p_improve == 0
    assert r.expected_gain == pytest.approx(-.25)


def test_insufficient_cascade_budget():
    s, cfg = setup(recovery_budget=2, repair_success=1, recompute_success=1)
    r = estimate_recovery_risk(s, "D0@v1", cfg)
    assert r.p_commit == 0 and r.expected_recovery_cost == 2
    assert r.distribution.expected_degradation == 0
    assert r.expected_gain == pytest.approx(-.5)


@pytest.mark.parametrize("mode", ["acquire", "derived"])
def test_consistent_with_original_planner(mode):
    s, cfg = setup(recovery_budget=10, recovery_mode=mode)
    s.record_verification("D5@v1", "fail")
    decision = JointPlanner(cfg, verification_depth=0).decide(s)
    for estimate in decision.ranking:
        r = estimate_recovery_risk(s, estimate.action.version_id, cfg)
        assert r.expected_total == pytest.approx(estimate.expected_total)
        assert r.distribution.expected_old == pytest.approx(decision.baseline_cost)
        assert 0 <= r.p_harm_given_commit <= 1


def test_explicit_limits_and_invalid_inputs():
    s, cfg = setup()
    with pytest.raises(ExactLimitExceeded):
        estimate_recovery_risk(s, "D0@v1", cfg, max_recovery_replays=1)
    with pytest.raises(ValueError):
        estimate_recovery_risk(s, "D0@v1", cfg, max_recovery_replays=0)
    s.recovery_semantics = "destructive"
    with pytest.raises(ValueError, match="transactional"):
        estimate_recovery_risk(s, "D0@v1", cfg)
