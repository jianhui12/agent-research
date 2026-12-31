import pytest

from dav.audit_hold import ARMS, AuditOnly, SUBSET, design, pack
from dav.audit_run import stream
from dav.audit_second import World


def test_comparison_respects_capacity_and_uses_independent_implementation():
    assert len(SUBSET["main"]) == 10
    for key, (rule, engine) in ARMS.items():
        t = stream("reverse", 141, 192, rule, 24, World, engine)
        assert 0 <= t["audits"] <= 24
        assert t["writes"] == t["receipt"] == t["success"]+t["wrong"]
        assert sum(t[k] for k in ("pre", "shock", "tail")) == t["success"]
        assert pack([t])["total"][0] == t["success"]
        if key == "free":
            assert t["audits"] == 0


def test_one_bill_never_spends_directly():
    a = AuditOnly(32)
    for _ in range(32):
        plan = a.quote(.015, .9)
        assert plan.direct == 0
        a.post(plan, "old")
    assert a.quote(.50, .1) is None and a.floor >= 0


def test_only_budget_study_reuses_customers():
    sets = []
    for group, n in (("main", 6), ("alt", 4), ("sweep", 5)):
        seeds = {design(group, j, k)[1] for j in range(n) for k in range(16)}
        assert len(seeds) == (16 if group == "sweep" else 16*n)
        assert all(seeds.isdisjoint(t) for t in sets)
        sets.append(seeds)
    with pytest.raises(ValueError):
        design("main", 1, 16)
