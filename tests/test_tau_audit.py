from dav.tau_audit import reachable


def test_distinct_queries():
    r=dict(v=[0,0],k=2,reviews={"a":[dict(value=1),dict(value=0)],
          "b":[dict(value=0),dict(value=1)]},
          scores={u:dict(y=int(u=="1,1")) for u in ("0,0","1,0","0,1","1,1")})
    assert reachable(r,["a"])==[0,0,0]
    assert reachable(r,["a","b"])==[0,0,1]
    r["k"]=1
    assert reachable(r,["a","b"])==[0,0,0]
