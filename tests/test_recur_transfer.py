import pytest
from dav.recur_transfer import jobs,sample,SCENES,online,select
from dav.recur_sim import jobs as past
from dav.recur_fresh import tasks
from dav.recur_flex import online as flex


def test_no_overlap():
    a={i for _,i in jobs()}
    assert a.isdisjoint(i for _,i in tasks()) and a.isdisjoint(i for _,i,_ in past())
    assert len(a)==384


def test_inputs():
    for g in SCENES:
        stream=sample(876503,g)
        assert len(stream)==48
        if g=="late":
            assert sum(row[5] for row in stream)==16
        for row in stream:
            assert row[5]==(row[6] and g!="joint")
        z=[x[5] for x in stream]
        for mode in (0,"curve"):
            m=online(z,mode=mode)
            assert sum(m)==24
            assert online([x if ask else None for x,ask in zip(z,m)],mode=mode)==m


@pytest.mark.parametrize("data",[None,.5,2,"0"])
def test_missing(data):
    for fn in (flex,online):
        with pytest.raises(ValueError):
            fn([data]*48)
