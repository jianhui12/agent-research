from dav.op_policy import *


def test_version_19():
    p=build('v19',[],"",None)
    assert type(p).__name__=='V19'
    h=[("agent",say("Can I get a ZIP code?")),("customer","I'm not sure I have it handy.")]
    q=p.run(h,lambda:17)
    assert "email" in q["kwargs"]["content"] and p.offered_email
    assert not need_identity(h+[("agent",action("find_user_id_by_email")),("tool","u")]+h)
    assert not need_identity([h[0],("customer","12345")])
    assert not build("noKeep14",[],"",None).keep
    assert not build("noExit19",[],"",None).exit_model
    assert not build("noKeep19",[],"",None).keep
