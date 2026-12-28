from dav.op_policy import *


def test_version_11():
    p=build('v11',[],"",None)
    assert type(p).__name__=='V11'
    h=[("customer","return"),("agent",action("find_user_id_by_email")),("tool","u"),
       ("agent",action("get_user_details",user_id="u")),("tool",'{"orders":["#W1","#W2"]}')]
    assert not unique_read(h)
    assert not unique_read(h+[("customer","order W4")])
    assert unique_read(h+[("customer","order W2")])==action("get_order_details",order_id="#W2")
    h[-1]=("tool",'{"orders":["#W1"]}')
    assert p.run(h,lambda:20)["kwargs"]["order_id"]=="#W1"
    h[-2]=("agent",action("get_user_details",user_id="v"))
    assert not account(h)
