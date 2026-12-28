from types import SimpleNamespace

import pytest

from dav.suffix_sample import assign
from dav.live_agent import Agent, compact
from dav.op_policy import action
from dav.tx_trial import Branch, Tape


def test_user_overlap():
    pools = {"multi": {"a": [1], "b": [2]}, "cancel": {"a": [3]}}
    assert [v["index"] for v in assign(pools, ("multi", "cancel"))] == [2, 3]
    with pytest.raises(ValueError):
        assign(pools, ("multi", "multi", "cancel"))


def test_candidate_visible_before_prerequisite():
    a = action("cancel_pending_order", order_id="#W1", reason="ordered by mistake")
    agent = Agent("plain", [], "", lambda *args: compact(a))
    agent.names.add(a["name"])
    agent.audit_candidates = True
    agent.trace = []
    agent.policy.prerequisite = lambda h, x: action("get_order_details", order_id="#W1")
    assert agent.propose([("customer", "cancel")], lambda: 10)["name"] == "get_order_details"
    assert agent.trace == [dict(kind="candidate", source="draft", index=1, action=a)]


def test_separate_replica_paths():
    tape = Tape()
    env = SimpleNamespace(data={}, user=SimpleNamespace(messages=[]))
    h = [("customer", "x"), ("agent", action("get_order_details")), ("tool", "{}")]
    def at(tag):
        meter = Branch({}, "t", None, tape, tag)
        meter.checkpoint(env, h, SimpleNamespace(event=None), True)
        return meter.path
    assert at("fresh_1_v29") == at("fresh_1_v29")
    assert len({at(False), at("fresh_1_v29"), at("fresh_2_v29")}) == 3
