import pytest
from dav.panel_verify import inspect


def test_seed_selection_and_error():
    d = dict(n=256, seeds={"rotate": [110, 111, 112]}, budget=12, quota=[2],
             paired={"rotate-128/guard": [[2, 1, 3, 2]]*3},
             rows={"rotate-128/guard": dict(success=6, wrong=3, writes=9, used=6,
                                           streams=3, n=768, stale=0, blocked=0)})
    assert [a[1] for a, _ in inspect(d)] == [110, 112]
    assert len(list(inspect(d, True))) == 3
    d["rows"]["rotate-128/guard"]["wrong"] = 0
    with pytest.raises(AssertionError):
        list(inspect(d))
