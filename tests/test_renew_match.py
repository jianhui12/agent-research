from math import log
import pytest
from dav.renew_bound import L
from dav.renew_run import make_bank, run_one
from dav.renew_same import ARMS, SCENES


def test_reserve():
    for arm in ("linear", "split", "frozen"):
        b = make_bank(arm)
        assert b.bill+L == pytest.approx(-log(.03))


@pytest.mark.parametrize("scene", SCENES)
def test_match(scene):
    rows = [run_one((scene, 101, 24576, 110, a)) for a in ARMS]
    for name in ("pre_bad", "pre_n", "signature"):
        assert len({r[name] for r in rows}) == 1
