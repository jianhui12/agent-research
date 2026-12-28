"""只用合成轨迹。覆盖参数错绑、确认后停止、真实预算截断和计数口径。"""
from types import SimpleNamespace
import json

import pytest

from dav.op_policy import action, describe, say
from dav.suffix_audit import diagnose, report
from dav.op_sample import group
from dav.tau_tasks import PIN


def cancel(oid="#W1"):
    return action("cancel_pending_order", order_id=oid, reason="ordered by mistake")


def history():
    return [
        ("customer", "example_private_text"),
        ("agent", action("find_user_id_by_email", email="private_email")),
        ("tool", "test_user"),
        ("agent", action("get_order_details", order_id="#W1")),
        ("tool", json.dumps(dict(user_id="test_user", order_id="#W1", status="pending"))),
    ]


def ticket(reply, reason="stop", logged=True):
    h, ref = history(), cancel()
    tr = [dict(kind="candidate", source="plan", action=ref, index=len(h))] if logged else []
    h.append(("agent", say(describe(h, ref))))
    if reply is not None:
        h.append(("customer", reply))
    return dict(hist=h, y=0, reason=reason, writes=0, trace=tr)


@pytest.mark.parametrize("reply,reason,stage", [
    ("yes ###STOP###", "stop", "confirm_stop"),
    ("yes ###STOP###", "timeout", "confirm_stop"),
    ("yes", "timeout", "assent_timeout"),
    ("yes, please", "steps", "assent_steps"),
    ("yes, but change it", "timeout", "assent_unrecognized"),
    (None, "timeout", "no_reply"),
])
def test_terminal_evidence(reply, reason, stage):
    c = diagnose(ticket(reply, reason), [cancel()], True)
    assert c["stage"] == {stage: 1}
    assert c["source"]["plan"] == 1


def test_legacy_template_does_not_reconstruct_payload():
    e = ticket("Yes ###STOP###", logged=False)
    c = diagnose(e, [cancel()])
    assert c["stage"] == {"text_confirm_stop": 1}
    assert c["formal"] == {"sent": 1, "stop": 1, "yes_stop": 1}
    assert c["source"]["any_structured"] == 0
    assert diagnose(e, [cancel("#W2")])["stage"] == {"unknown_legacy": 1}
    assert diagnose(e, [cancel("#W2")], True)["stage"] == {"no_exact_logged": 1}


def test_no_budget_claim_if_agent_continued():
    e = ticket("yes", "timeout")
    e["hist"].append(("agent", say("What else?")))
    assert diagnose(e, [cancel()], True)["stage"] == {"assent_no_write": 1}


def test_exact_review_lost_and_gate_block():
    e = dict(hist=history(), y=0, reason="timeout", writes=0,
             event=dict(draft=cancel(), alt=cancel("#W2"), index=5))
    assert diagnose(e, [cancel()])["stage"] == {"candidate_no_matching_ticket": 1}
    tasks = diagnose(e, [cancel(), cancel("#W2")])["tasks"]
    assert tasks["all_structured"] == 1 and tasks["all_admissible"] == 0
    assert diagnose(e, [cancel()])["tasks"]["all_admissible"] == 1
    e["trace"] = [dict(kind="candidate", source="plan", index=5, action=cancel("#W2"))]
    assert diagnose(e, [cancel("#W2")], True)["stage"] == {"gate_block": 1}
    assert diagnose(e, [cancel("#W2")] * 2, True)["tasks"]["all_structured"] == 0


def test_multiplicity_and_error_are_not_success():
    e = ticket("Yes")
    e["hist"] += [("agent", cancel()), ("tool", "{}"),
                  ("agent", cancel("#W2")), ("tool", "Error: rejected")]
    e["writes"] = 2
    c = diagnose(e, [cancel(), cancel(), cancel("#W2")], True)
    assert c["tasks"]["partial"] == 1 and not c["tasks"]["ok"]
    assert c["stage"] == {"duplicate_unresolved": 1, "tool_error": 1}
    assert c["effects"] == {"reference": 3, "matched": 1, "missing": 2, "extra": 0}
    assert c["missing_tool"] == {"cancel_pending_order": 2}
    assert c["partial_relative_to_first_hit"] == {"before_only": 1, "after": 1}


def test_binding_and_unknown_fields_never_emit_values():
    a = action("return_delivered_order_items", order_id="#W1", item_ids=["1", "2"],
               payment_method_id="p")
    b = dict(a, kwargs=dict(a["kwargs"], item_ids=["2", "1"], payment_method_id="q",
                            private_field="secret"))
    e = dict(hist=history(), y=0, reason="stop", writes=0,
             trace=[dict(kind="candidate", source="draft", action=b, index=5)])
    c = diagnose(e, [a], True)
    assert c["mismatch"] == {"payment_method_id": 1, "item_ids": 1, "other": 1}
    assert c["unseen"]["same_tool_other_fields"] == 1
    assert c["effects"]["matched"] == 0
    assert "secret" not in json.dumps(c) and "private_field" not in json.dumps(c)


def test_report_is_aggregate_and_rejects_incomplete_batches(tmp_path):
    t = dict(domain="retail", split="train", index=0, group=group("test_user"))
    m = dict(tasks=[t], arms=["v29"], source=PIN, done=1, total=1, deadline=20,
             commit="deadbeef", candidate_log=1)
    row = dict(t, arms={"v29": ticket("yes ###STOP###")})
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    (tmp_path / "summary.json").write_text(json.dumps(dict(n=1, arms={"v29": {"ok": 0}})))
    (tmp_path / "errors.jsonl").write_text("")
    (tmp_path / "panel.jsonl").write_text(json.dumps(row) + "\n")
    catalog = [SimpleNamespace(user_id="test_user", actions=[SimpleNamespace(**cancel())])]
    result = report(tmp_path, catalog)
    assert result["arms"]["v29"]["single_no_write"]["stage"] == {"confirm_stop": 1}
    for marker in ("#W1", "private", "test_user", "###STOP###", group("test_user")):
        assert marker not in json.dumps(result)
    (tmp_path / "errors.jsonl").write_text("error")
    with pytest.raises(ValueError):
        report(tmp_path, catalog)
