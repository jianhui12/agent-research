import pytest

from dav.stream_trace import replay


def test_small_replay_does_not_claim_a_long_horizon_guarantee():
    first = replay("joint", 3317, 65)
    assert first["start"] is None and first["max_after"] == first["mature"] == 0
    assert first["uniform"] is None and first["final"][0] <= 65
    assert first == replay("joint", 3317, 65)
    with pytest.raises(AssertionError):
        replay("joint", 3317, 65, ref=[1])
