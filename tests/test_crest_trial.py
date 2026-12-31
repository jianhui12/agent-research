import pytest
from dav.crest_trial import options,CORE_ARMS,SAVE
from dav.crest_run import world,run,ADDED,FIELDS


def test_split():
    def ids(name):
        d=options(name)[2]
        return set(z for v in d.values() for z in v)
    assert ids("double")==ids("triple")==ids("main")
    assert len(ids("main"))==224 and len(ids("stress"))==96
    assert not ids("main") & ids("stress")
    assert min(ids("main"))>682710
    assert len(set(SAVE))==len(SAVE) and set(SAVE)<=set(FIELDS+ADDED)
    with pytest.raises(ValueError): options("pilot")


def test_late():
    cuts,p,c=world("offset",701432,24576)
    assert cuts==[0,12288,24576]
    assert sum(x>0 for x in p)>=2500 and not any(p[:1650])
    assert not any(c.pair(i,1)[0] for i in range(48))


@pytest.mark.parametrize("arm",["fixed","surge","spread"])
def test_gold_isolation(arm):
    rows=[]
    for s in ("restart","blind","mismatch"):
        r=run((s,701421,12288,512,arm,5))
        z=dict(zip(FIELDS+ADDED,r,strict=True))
        rows.append(tuple(z[k] for k in ("success","wrong","used","opens","bad_errors")))
    assert rows[0]==rows[1]==rows[2]
