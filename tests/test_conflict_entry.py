import json
from dav.conflict_entry import entry
from dav.intent_probe import prefix


def test_missing_not_equal_to_conflicting_identifier():
    h = prefix()
    assert entry(h) == "echoed"
    u = json.loads(h[4][1])
    u.pop("user_id")
    h[4] = ("tool",json.dumps(u))
    assert entry(h) == "matched_no_echo"
    h[4] = ("tool",json.dumps(dict(u,user_id="other")))
    assert entry(h) == "mismatch"
    h[3][1]["kwargs"]["user_id"] = "other"
    assert entry(h) == "no_profile"
