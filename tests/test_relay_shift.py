from dav.relay_run import run_one, FIELDS
from dav.relay_stop import Stop
import pytest


def test_stopping():
    t=Stop()
    assert not t.feed(3,True)
    assert t.feed(5,True)
    t.clear(100)
    assert not t.feed(4,True) and not t.score
    assert Stop(True).feed(1,True)


@pytest.mark.parametrize("scene", ["surprise","relapse","pulses","silent","clean"])
def test_degradation(scene):
    a,b = [dict(zip(FIELDS,run_one((scene,619,12288,280,name)))) for name in ("monitor","wide")]
    assert a["unsafe_n"] == b["unsafe_n"]
    if scene=="clean":
        assert not a["bad_writes"]
    elif scene!="silent":
        assert a["bad_writes"] and b["bad_writes"]
        assert a["epochs"]>=b["epochs"]==0
    assert a["used"]<=280 and not a["stale"]
