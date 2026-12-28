import pytest
from dav.conflict_sample import allocate, BALANCED, LIGHT


def test_disjoint_replication_and_sparse():
    p = {k:{k+str(i):[i] for i in range(10)} for k in set(BALANCED)}
    data, slots = allocate(p)
    assert slots == BALANCED
    assert len(set(r["group"] for v in data.values() for r in v)) == 25
    p["modify"] = {str(i):[i] for i in range(4)}
    data, slots = allocate(p)
    assert slots == LIGHT
    p["exchange"] = {str(i):[i] for i in range(7)}
    assert not allocate(p)[0]["replication"]
    with pytest.raises(ValueError):
        allocate({})
