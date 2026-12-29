from dav.intent_probe import prefix,draft
from dav.intent_scope import ticket
from dav.open_transfer import crossed, issued, stress


def test_stress_separates_approval_and_contamination():
    h = prefix()
    a = draft(h)
    t = ticket(h,a,"brief")
    z = stress(h,t)
    assert z["accepted_yes"]==1
    assert not any(z[k] for k in ("stale_accepted","changed_order_accepted","accepted_withdraw",
                                   "accepted_stop","accepted_qualified"))
    e = dict(hist=h+[("agent",t["ask"]),("customer","Yes.")],writes=0,trace=[
        dict(kind="candidate",index=len(h),source="plan",action=a),
        dict(kind="disclose",index=len(h),version=t["scope"],form="brief")])
    assert issued(e)==z


def test_no_future_evidence_added():
    h=prefix()
    a=draft(h)
    e=dict(hist=h,trace=[],writes=0,y=0,reason="stop")
    assert crossed(e,"v37",a)["users_neither"]==1
    e["trace"]=[dict(kind="space",index=1,choices=[],prior=None)]
    assert crossed(e,"v37",a)["users_neither"]==1
    e["trace"].append(dict(kind="space",index=len(h),choices=[a],prior=None))
    z=crossed(e,"v37",a)
    assert z["at_neither"]==1 and z["at_both"]==1 and z["users_both"]==1
