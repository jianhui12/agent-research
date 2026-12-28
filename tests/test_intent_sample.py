import pytest
from dav.intent_sample import panels


def pools(n):
    return {k: {k+str(i): [j*100+i] for i in range(n if k=="multi" else 6)}
            for j,k in enumerate(("multi","cancel","return","exchange","modify"))}


def test_fresh_panels_and_infeasible_split():
    p = panels(pools(8))
    assert list(map(len, p.values())) == [12,12,1]
    assert len({x["group"] for v in p.values() for x in v}) == 25
    assert panels(pools(7))["replicate"] == []
    with pytest.raises(ValueError):
        panels(pools(3))
