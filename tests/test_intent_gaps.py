from collections import Counter

from dav.intent_gaps import reason, audit
from dav.intent_probe import prefix, draft
from dav.tx_policy import key


def test_wrong_old_item_and_no_effect_score():
    h = prefix()
    ref = draft(h)
    a = dict(ref, kwargs=dict(ref["kwargs"], item_ids=["unknown"]))
    assert reason(h,a) == "old_item"
    e = dict(trace=[dict(kind="candidate", source="plan", index=len(h), action=a),
                    dict(kind="blocked")], hist=h, writes=0, y=1)
    c = audit(e, Counter([key(ref)]))
    assert c["blocked"] == c["affected"] == c["ok_without_write"] == 1
    assert not c["ok_all_exact"] and not c["blocked_exact"]
