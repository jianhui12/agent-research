import pytest
from dav.op_policy import say, action
from dav.pre_checks import adjacent, inspect


@pytest.mark.parametrize("reply,allowed",[("Yes.",True),("Ordered by mistake.",False),
    ("Yes. ###STOP###",False),("Yes, but use another card.",False),("No.",False)])
def test_immediate_only(reply,allowed):
    h=[("agent",say("May I cancel?")),("customer",reply)]
    assert adjacent(h,2)==allowed
    assert not adjacent(h+[("agent",action("get_order_details",order_id="#W1")),("tool","{}")],4)


def test_strict_does_not_imply_authorization():
    a=action("cancel_pending_order",order_id="#W1",reason="ordered by mistake")
    h=[("agent",say("What was your reason?")),("customer","Ordered by mistake."),("agent",a),("tool","{}")]
    z=inspect(dict(hist=h,trace=[],reason="stop",writes=1,y=1),a)
    assert z["strict"] and not z["strict_with_adjacent"]
