import pytest
from dav.renew_run import run_one
from dav.renew_handoff import ARMS


@pytest.mark.parametrize("a", ARMS)
def test_controlled_history(a):
    args = ("handoff", 444, 24576, 90, a)
    r = run_one(args)
    assert r["pre_n"] <= 4096 and r["pre_bad"] > 0 and r["used"] <= 90
    assert not r["stale"] and not r["blocked"]
    if a == "safe":
        assert r.get("old", 0) == 0
