import pytest
from dav.open_sample import reserve


def test_no_reuse_and_no_replacement():
    pool = {"cancel":{str(i):[i] for i in range(14)}, "modify":{"5":[200]}}
    old = dict(dev=[{"group":"1"}],smoke=[{"group":"2"}],replication=[{"group":"3"}])
    p = reserve(pool,old)
    assert len(p["dev"])==10 and len(p["smoke"])==1
    assert len({x["group"] for x in p["dev"]+p["smoke"]} - {"1","2","3"}) == 11
    assert p == reserve(dict(reversed(list(pool.items()))),old)
    with pytest.raises(ValueError):
        reserve({"cancel":{"1":[2],"6":[6]}},old)
