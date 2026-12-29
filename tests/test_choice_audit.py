"""聚合审计针对程序口径的单元测试，不计入模型交互。"""
from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dav.choice_audit import (G, M, attribution, contrast, decisions, outcome,
                              provider, total, verify_assignment)
from dav.intent_probe import prefix
from dav.op_policy import action, say
from dav.op_sample import group
from dav.tx_policy import build


def test_panel_module_selection_is_explicit_and_lazy(monkeypatch):
    import dav
    from dav import choice_panel
    assert provider("choice44") is choice_panel
    sentinel = object()
    monkeypatch.setattr(dav, "choice_extra", sentinel, raising=False)
    assert provider("extra44") is sentinel
    with pytest.raises(ValueError):
        provider("choice44+extra44")


def issued_return(reply="Yes, please submit the return."):
    h = prefix()
    a = build("v43", [], "", None)
    a.audit_candidates = True
    prompt = a.run(h, lambda: 12.)
    ref = a.ticket["action"]
    h.extend([("agent", prompt), ("customer", reply)])
    if reply == "Yes, please submit the return.":
        w = a.run(h, lambda: 9.)
        assert w == ref
        h.extend([("agent", w), ("tool", "{}")])
    yes = int(len(h) == 11)
    return dict(hist=h, trace=a.trace, writes=yes, reason="stop", flagged=0, y=yes), ref


def test_visible_grant_does_not_imply_hidden_goal_success():
    e, ref = issued_return()
    c, stage, _, _ = outcome(e, ref, True)
    assert stage == "strict" and c["strict"] == c["ticket_ok"] == c["accepted_named"] == 1
    other = deepcopy(ref)
    other["kwargs"]["item_ids"].append("new-item")
    e["y"] = 0
    z, stage, _, _ = outcome(e, other, True)
    assert stage == "off_reference" and z["extra_effects"] == z["accepted_grant"] == 1
    assert not z["strict"] and not z["exact_disclosed_users"]


def test_dispatch_must_match_the_issued_version():
    e, ref = issued_return()
    next(x for x in e["trace"] if x["kind"] == "dispatch")["version"] = {}
    with pytest.raises(ValueError):
        outcome(e, ref, True)


def test_stop_and_unparsed_yes_are_separate():
    e, ref = issued_return("Yes. ###STOP###")
    c, stage, _, _ = outcome(e, ref, True)
    assert stage == "stop" and c["yes_stop"] == 1 and c["unparsed_yes_prefix"] == 0
    e["hist"][-1] = ("customer", "Yes, but only if free.")
    d, stage, _, _ = outcome(e, ref, True)
    assert d["unparsed_yes_prefix"] == 1 and not d["valid_users"]
    assert stage == "not_authorized"


def test_plain_success_is_not_an_inferred_ticket():
    a = action("cancel_pending_order", order_id="#W1", reason="ordered by mistake")
    h = [("agent", say("Why?")), ("customer", "Ordered by mistake."),
         ("agent", a), ("tool", "{}")]
    e = dict(hist=h, trace=[], writes=1, flagged=1, reason="stop", y=1)
    c, stage, _, _ = outcome(e, a, False)
    assert stage == "strict" and c["accepted_no_proxy_users"] == 1
    assert "ticket_fail" not in c and "ticket_ok" not in c


@pytest.mark.parametrize("tight,second", [(True, True), (False, False)])
def test_budget_and_model_are_validated_per_account(tight, second):
    label = dict(tight=tight, second=second)
    model = M if second else G
    cap = 10 if tight else 18
    e = dict(calls=[dict(role="user", model=model), dict(role="judge", model=M)],
             steps=cap, limit=cap, reason="steps")
    assert verify_assignment(e, label) == model
    with pytest.raises(ValueError):
        verify_assignment(e, dict(label, second=not second))
    with pytest.raises(ValueError):
        verify_assignment(e, dict(label, tight=not tight))
    with pytest.raises(ValueError):
        verify_assignment(dict(e, steps=cap+1), label)


def test_timeout_decision_is_not_an_issued_action():
    h = prefix()
    d = dict(kind="decision44", index=len(h), action="joint", baseline="field",
             slots=7, seconds=4., score=.2, altered=True, n=3)
    e = dict(hist=h, trace=[d], reason="timeout", limit=10)
    c, moves = decisions(e, {})
    assert c["multiple"] == c["not_sent"] == c["altered"] == moves["field->joint"] == 1
    assert c["ask_response"] == 0
    d["slots"] = 15
    with pytest.raises(ValueError):
        decisions(e, {})


def test_counterfactual_decomposition_uses_strict_not_environment_score():
    def episode(x):
        return dict(nodes=[["action", "same", x, ["state", "memory", 5, 3, 1]]],
                    y=1, path=x, hist=[], s=15.)
    rows = [dict(arms=dict(a=episode("new"), b=episode("base"))),
            dict(arms=dict(a=episode("same"), b=episode("same")))]
    left = [dict(n=1, score=1, strict=1), dict(n=1, score=1, strict=0)]
    right = [dict(n=1, score=1, strict=0), dict(n=1, score=1, strict=0)]
    z = contrast(rows, "a", "b", left, right, np.ones((10, 2))/2)
    assert z["score"]["wtl"] == [0, 2, 0] and z["strict"]["wtl"] == [1, 1, 0]
    assert z["fork"]["paired_net"] == z["fork"]["identical"] == 1
    assert z["fork"]["outside_net"] == z["fork"]["paired_gain"] == 0
    strata = attribution(dict(a=left, b=right), {"tight":[0]}, "a", ["a", "b"])
    assert strata["tight"]["b"]["target_win"] == 1
    assert strata["tight"]["a"]["n"] == 1


def test_revision_effect_is_replayed_and_summary_is_json_only():
    h = prefix()
    h[0] = ("customer", "Cancel order #W1 by mistake.")
    h[-1] = ("tool", json.dumps(dict(json.loads(h[-1][1]), status="pending")))
    a = build("v41", [], "", None)
    a.audit_candidates = True
    first = a.run(h, lambda: 16.)
    prior = a.ticket["action"]
    h.extend([("agent", first), ("customer", "Actually the reason is that I no longer need it.")])
    second = a.run(h, lambda: 13.)
    h.extend([("agent", second), ("customer", "Yes.")])
    final = a.run(h, lambda: 9.)
    assert final["name"] == "cancel_pending_order" and final != prior
    h.extend([("agent", final), ("tool", "{}")])
    ep = dict(hist=h, event=None, trace=a.trace, writes=1, reason="stop", y=1, s=12.,
              steps=6, limit=10, flagged=0, calls=[dict(role="user", model=M)],
              nodes=[["action", "prefix", "updated", ["public", "left", 9, 4, 2]]])
    base = dict(ep, hist=h[:7], y=0, steps=3, trace=[], writes=0,
                nodes=[["action", "prefix", "stopped", ["public", "right", 9, 4, 2]]])
    record = dict(arms=dict(plain=base, main=ep), group=group("test_user"), index=0)
    old, new = [SimpleNamespace(user_id="test_user", actions=[SimpleNamespace(**x)])
                for x in (prior, final)]
    label = dict(revision=True, second=True, tight=True, size=0, kind="cancel",
                 partial=False, alternative=True)
    data = total([record], ["plain", "main"], [old], [new], [label])
    parsed = json.loads(json.dumps(data, allow_nan=False, sort_keys=True))
    chain = parsed["revision"]["main"]
    assert chain["chain_with_cue"] == chain["complete_chain"] == 1
    assert not chain["initial_approved"] and not chain["old_write"]
    assert parsed["arms"]["main"]["accepted_grant_users"] == 1
    assert parsed["pairs"]["plain"]["strict"]["wtl"] == [1, 0, 0]
    assert parsed["strata"]["model/" + M]["main"]["strict"] == 1
