from dav.open_path import closest, exact_p, path
from dav.intent_probe import prefix, draft
from dav.op_policy import action


def test_exact_p():
    assert exact_p(0,0)==exact_p(1,1)==1.
    assert exact_p(6,0)==exact_p(0,6)==.03125


def test_no_label_in_candidate():
    h = prefix()
    ref = draft(h)
    assert closest([],ref)=="none" and closest([ref],ref)=="exact"
    alt = action(ref["name"],**dict(ref["kwargs"],item_ids=[]))
    assert closest([alt],ref)=="item_ids"
    e = dict(hist=h, trace=[dict(kind="space", missing="payment", choices=[])],
             y=0,writes=0,reason="steps")
    z = path(e,ref)
    assert z["stage"]=={"space_payment":1} and z["nearest"]=={"none":1}
    assert z["funnel"]["possible"]==1 and z["funnel"]["exact_draft"]==0
