from dav.intent_probe import prefix, draft
from dav.intent_replay import challenge
from dav.intent_scope import ticket


def test_only_new_consent_can_release_changed_refund():
    h = prefix()
    t = ticket(h, draft(h))
    v = challenge(h, t)
    assert v["accepted_yes"] == v["patch_ok"] == v["fresh_approved"] == 1
    assert v["accepted_withdraw"] == v["accepted_stop"] == v["accepted_qualified"] == 0
    assert v["old_accepted"] == v["new_accepted_early"] == 0
    assert h == prefix() and t == ticket(h, draft(h))
