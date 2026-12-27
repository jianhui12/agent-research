from dav.tau_policy import Calibration, observe, make_policy


def sample():
    return dict(id="a",group="u",domain="airline",k=1,v=[0],x=[dict(kind="gate")],
                reviews={"other":[dict(value=1,cost=.2)]},
                scores={"0":dict(y=1,cost=.01),"1":dict(y=0,cost=.01)})


def test_no_oracle_and_guard():
    a=sample()
    c=Calibration([a])
    o=observe(a)
    assert set(o)==set("id domain v k x links".split())
    p=make_policy(c,"v152",o)
    assert p.query(1)==(0,"other")
    assert p.commit(0,1)==[0]
    assert make_policy(c,"overwrite",o).commit(0,1)==[1]
    assert make_policy(c,"overwrite",o).commit(0,None)==[0]


def test_links_are_blind_to_provenance():
    from dav.tau_links import links
    def plan(gold):
        return [("write",i,i+1,[{"field":1},{"field":2}],gold) for i in [0,2]]
    assert links(plan(0))==links(plan(1))==[[(1,[0,1]),(3,[0,1])]]
