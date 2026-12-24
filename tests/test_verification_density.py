from types import SimpleNamespace

from dav.risk_joint_planner import RiskPlan
from dav.verification_density import by_density


S = RiskPlan("stop", None, 12, 0)
R = RiskPlan("recover", "a", 8, 0)
A = RiskPlan("verify", "a", 4, 0)
B = RiskPlan("verify", "b", 5, 0)
V = {"a": SimpleNamespace(verify_cost=2), "b": SimpleNamespace(verify_cost=1)}


def test_uses_net_gain_relative_to_best_direct():
    assert by_density([A, B, R], S, A, V) == B
    assert by_density([A, B], S, A, V) == B
    c = RiskPlan("verify", "b", 7, 0)
    assert by_density([A, c, R], S, A, V) == A
    assert by_density([A, c], S, A, V) == c


def test_density_tie_prefers_original_lower_q_and_is_order_invariant():
    tie = RiskPlan("verify", "b", 6, 0)
    assert by_density([tie, R, A], S, A, V) == A
    assert by_density([A, R, tie], S, A, V) == A


def test_no_change_to_stop_or_recover_and_zero_cost_guard():
    for action in (S, R):
        assert by_density([], S, action, {}) == action
    versions = dict(V, b=SimpleNamespace(verify_cost=0))
    assert by_density([A, B, R], S, A, versions) == B
    bad = RiskPlan("verify", "b", 8, 0)
    assert by_density([A, bad, R], S, A, versions) == A
