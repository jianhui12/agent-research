from dav.intent_probe import prefix, draft
from dav.intent_failure import classify
from dav.op_policy import action, say


def test_phase_error_and_redaction():
    h = prefix()
    user = h[0][1]
    refs = [draft(h)["kwargs"]]
    a = action("find_user_id_by_email", email="x")
    bad = [("customer",user), ("agent",a), ("tool","Error: user not found private"),
           ("agent",say("What is your email?")), ("customer","###STOP###")]
    e = dict(hist=bad, reason="stop", y=0, writes=0, errors=1, trace=[])
    r = classify(e, refs)
    assert r["stage"]["no_identity"] == 1
    assert r["no_write_last"]["verify"] == r["first_error"][a["name"]] == 1
    assert "private" not in str(r)
    e.update(hist=h, errors=0)
    assert classify(e, refs)["stage"]["no_candidate"] == 1
    e["trace"] = [dict(kind="candidate", index=7, source="plan", action=draft(h))]
    assert classify(e, refs)["stage"]["candidate_no_disclosure"] == 1
