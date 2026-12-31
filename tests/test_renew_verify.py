import pytest
from dav.renew_verify import select


def test_integrity():
    s = dict(stale=0, blocked=0, success=6, wrong=3, writes=9, used=3, streams=3, n=30)
    d = dict(rows={"normal/legacy": s}, quota=2, n=10, seeds={"normal": [41, 42, 43]},
             fields=["success", "wrong", "writes", "used"],
             paired={"normal/legacy": [[2, 1, 3, 1]]*3})
    assert [j[0][1] for j in select(d)] == [41, 43]
    assert len(list(select(d, True))) == 3
    s["used"] -= 1
    with pytest.raises(AssertionError):
        list(select(d))
