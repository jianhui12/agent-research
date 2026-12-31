import pytest
from dav.crest_live import ARMS, Allocation, Lease, keys, interact, decisions, scenario


def task():
    return ("o","card",[(1,2,"first","color",[1,2],["red","blue"]),
                        (2,4,"second","size",[3,4],["M","L"])])


@pytest.mark.parametrize("m",ARMS)
def test_renew(m):
    users=[[task()] for _ in range(10)]
    rows=[interact(task(),i,i,10,lambda prompt,n:0) for i in range(10)]
    got=list(decisions(m,rows,users))
    assert all((x[2]==-1)==(m=="expired") for x in got)
    if m in ("fixed","adaptive"):
        assert sum(x[3] for x in got)==5
    if m=="bound":
        for j,row in enumerate(got):
            bit=1<<scenario(task(),j,j,10)[2]
            assert not (row[2]^row[1])&bit


def test_token():
    t=Lease()
    t.approve(0,True)
    t.change()
    assert not t.consume(0)
    t.approve(1,True)
    assert not t.consume(0) and not t.consume(1)
    t.approve(1,True)
    assert t.consume(1) and not t.consume(1)
    t.approve(2,False)
    assert not t.consume(2)


def test_unknown_and_split():
    assert not set(keys("dev")) & set(keys("test"))
    assert len(keys("test"))==168
    assert interact(task(),0,0,10,lambda *x:None)==[0]+[-1]*6
    with pytest.raises(ValueError): keys("invalid")


def test_position():
    for j in range(168):
        _,_,k,goal,seen=scenario(task(),j+10,j,168)
        assert (goal^seen)==((1<<k) if 56<=j<112 else 0)
    a=Allocation("adaptive",168)
    assert sum(a.ask(j) for j in range(168))==84
