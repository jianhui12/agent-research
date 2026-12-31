import pytest
from dav.relay_run import FIELDS,run_one
from dav.relay_repeat import one
from dav.relay_long import SCENES,LEVELS


@pytest.mark.parametrize("name",SCENES)
def test_combined(name):
    s = dict(zip(FIELDS,run_one((name,81,16384,280,"sentinel"))))
    assert not s["blocked"] and s["used"]<=280
    assert s["opens"]<=s["epochs"]
    if name=="collapse":
        assert s["channel"] and s["unsafe"]


def test_no_power_and_power():
    assert all(t==[0,0] for t in one((1.,2,3)))
    assert all(t==[3,3] for t in one((0.,2,3)))
    assert LEVELS[0]*2==LEVELS[1]
