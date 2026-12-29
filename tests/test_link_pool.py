import pytest
from dav.live_pool import PAIR, placement, DIGEST, EXTRA
from dav.link_sample import NAMES


def test_full_residency_and_alias():
    assert placement()==PAIR
    assert NAMES["lk39r2"]==NAMES["lk39r"]=="dev"
    for device in (0,1):
        plan=placement(device)
        assert set(plan)=={device} and len(plan[device])==4
        assert set(plan[device])==set(DIGEST)|set(EXTRA)
    with pytest.raises(ValueError):
        placement(2)
