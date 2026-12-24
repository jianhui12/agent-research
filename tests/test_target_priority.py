from dav.risk_joint_planner import RiskPlan
from dav.target_priority import prioritize


def test_target_requires_strict_gain_over_best_direct():
    s = RiskPlan("stop", None, 10, 0)
    r = RiskPlan("recover", "u", 6, 1)
    v = RiskPlan("verify", "u", 2, .2)
    t = RiskPlan("verify", "t", 6, 0)
    assert prioritize([v, r, t], s, v, {"t"}) == v
    assert prioritize([t, v], s, v, {"t"}) == t
    assert prioritize([t, v], s, v, {"previous"}) == v


def test_preserve_kind_and_pick_cheapest_eligible_target():
    s = RiskPlan("stop", None, 10, 0)
    r = RiskPlan("recover", "u", 8, 0)
    v = RiskPlan("verify", "u", 2, .2)
    a = RiskPlan("verify", "t", 4, 0)
    b = RiskPlan("verify", "b", 3, .2)
    plans = [a, b, v, r]
    for unchanged in (s, r, b):
        assert prioritize(plans, s, unchanged, {"t", "b"}) == unchanged
    assert prioritize(plans, s, v, {"t", "b"}) == b
