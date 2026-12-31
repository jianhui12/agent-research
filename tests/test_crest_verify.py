import pytest
from dav.crest_verify import load,ordered,options
from dav.crest_run import run,FIELDS,ADDED


@pytest.mark.parametrize("part",("main","stress","double","triple"))
def test_rows(part):
    d=load(part+"119")
    scenes,arms,seeds,_=options(part)
    assert len(list(ordered(part,d)))==32*len(arms)*len(scenes)


def test_tail():
    tail=[0]*3
    args=("stable",702199,12288,175,"surge",5)
    row=run(args,tail)
    assert row==run(args)
    x=dict(zip(FIELDS+ADDED,row,strict=True))
    assert 0<=tail[1]<=tail[0]<=x["writes"]
    assert 0<=tail[2]<=tail[1]<=x["wrong"]
    if tail[0]>0: assert x["waste"]<5
