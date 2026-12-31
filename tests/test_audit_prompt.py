import pytest

from dav.audit_prompt import CASES, block, potential
from dav.audit_world import Law


def test_audit_is_sampled_from_all_customers_including_dropout():
    for s in (1., 0.):
        result = block(1351, Law(quit=s, fresh=1.), 128)
        assert result["V"]["sample"] == result["T"]["sample"] == 4
        if s:
            assert result["V"]["public"] == result["V"]["new"] == 0
    with pytest.raises(ValueError):
        block(1, CASES["weak"], 129)


def test_zero_power_does_not_imply_no_effect():
    result = block(1911, Law(sensitivity=(0.,), fresh=1., quit=0.), 128)
    assert result["truth"]["public"] == 0 and result["truth"]["new"] > 0
    assert result["V"]["new"] == 4
    for i in range(72):
        t = potential(i, 8128, CASES["good"], "T")
        v = potential(i, 8128, CASES["good"], "V")
        assert t["old"] == v["old"] and v["new"] >= t["new"]
