import numpy as np
from dav.live_agent import policy
from dav.live_budget import compute,count_at


def test_prefix_and_auc():
    seq=np.array([[0,1,2],[2,0,1]])
    y=np.array([1,0,1])
    t=np.array([10,40,3])
    k=np.array([2,2,2])
    assert list(count_at(t,y,k,seq,14,6))==[1,2]
    assert list(count_at(t,y,k,seq,80,3))==[1,1]
    r={"arms":{a:dict(s=15,y=1,review=2) for a in ("left","right")}}
    s=compute([r,r],["left","right"],15,2,reps=3,draws=4)
    assert s["left"]["within"]==1 and s["right"]["auc"]==.8
    assert s["left"]["exact_p"]==1 and s["left"]["diff_within"]==0


def test_canonical_only():
    p=policy("canonical")
    d=dict(name="get_order_details",kwargs=dict(order_id="W12"))
    h=[("customer","W12"),("agent",dict(name="find_user_id_by_email",kwargs={})),("tool","uid")]
    assert p.prerequisite(h,d)["kwargs"]["order_id"]=="#W12"
    assert p.prerequisite([],d) is None and not p.eligible(h,d)
