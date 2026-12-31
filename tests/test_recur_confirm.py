import pytest
from dav.recur_confirm import confirm, paired, FROZEN, manifest


def test_freeze():
    assert FROZEN==manifest()


def test_signs():
    assert paired([1]*8,[1]*8)["p"]==1
    a=paired([2]*8,[1]*8)
    assert a["p"]==2/256 and a["net"]==8 and a["interval"]==[a["pp"]]*2
    with pytest.raises(ValueError):
        paired([],[])


def test_totals():
    rows=[(None,(i%2,1),(1-i%2,0)) for i in range(384)]
    c=confirm(rows)
    assert c["correct"]["pp"]==100 and c["wrong"]["pp"]==-100
    with pytest.raises(AssertionError):
        confirm(rows[:-1])
