from dav.conflict_loss import delta, explain
from dav.intent_probe import prefix, draft, GIFT
from dav.op_policy import say


def test_nearest_field_at_eligible_boundary():
    h = prefix()
    a = draft(h)
    b = dict(a,kwargs=dict(a["kwargs"],payment_method_id=GIFT))
    tr = [dict(kind="candidate",index=len(h),source="alt",action=b)]
    e = dict(hist=h+[("agent",say("clarify"))],trace=tr,writes=0,y=0)
    z = explain(e,a)
    assert z["nearest_payment_method_id"] == z["missing_ready"] == 1
    assert delta(a,a) == (0,"exact")
    assert delta(dict(a,name="other"),a)[1] == "operation"
    assert delta(dict(a,kwargs=dict(a["kwargs"],order_id="#W2")),a)[1] == "order"
    assert explain(dict(e,hist=h[:2],trace=[]),a)["missing_not_identified"] == 1
