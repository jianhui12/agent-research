import pytest

from dav.audit_calibrate import Calibrated, Method, Residual
from dav.audit_run import stream


def test_branch_balance_identity():
    for p in (.08, .25, .9, 1.):
        for target in (0, 1):
            for raw in (0., .3, .97, 1.):
                a = Residual()
                _, direct = (1-target, target-raw)
                a.update(raw, p, "old" if target else "clean", "any")
                assert p*a.s == pytest.approx((1-p)*direct)
                a.update(raw, p, "written", "any")
                assert p*a.s == pytest.approx((1-p)*direct)


def test_pathwise_bound_even_when_proposals_are_perverse():
    a = Residual()
    for i in range(5000):
        raw = 0. if i%500 < 250 else 1.
        a.update(a.forecast(raw), .08, "both" if not raw else "clean", "old")
        assert abs(a.s) <= 1/a.eta+11.5
    assert a.width(2048) > a.width(128)
    with pytest.raises(ValueError):
        a.update(.2, 0., "clean", "old")


def test_both_markers_and_no_fake_label_on_missing():
    r = [Residual() for _ in range(3)]
    for a, key in zip(r, ("any", "new", "old")):
        a.update(0., .1, "missing", key)
        a.update(0., .1, "both", key)
    assert [a.s for a in r] == [18., 9., 9.]


def test_predictions_evaluated_only_on_direct_writes_with_support():
    for cap in (0, 48):
        t = stream("late", 2813, 512, Method(), cap, factory=Calibrated)
        assert t["score_n"] <= t["writes"]-t["certified"]
        assert t["score_bad"] <= t["wrong"] and t["score_sum"] <= t["score_n"]
        if not cap:
            assert t["score_n"] == 0
