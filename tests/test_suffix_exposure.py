from dav.op_policy import action, say
from dav.suffix_exposure import exposure


def test_cue_windows_and_alignment():
    a = action("cancel_pending_order", order_id="#W1", reason="ordered by mistake")
    b = action("return_delivered_order_items", order_id="#W2")
    h = [("customer", "Cancel #W1"), ("agent", say("Continue?")),
         ("customer", "Also return #W2"), ("agent", say("Which item?")),
         ("customer", "###STOP###")]
    d = dict(kind="candidate", index=1, source="draft", action=a)
    g = dict(kind="suffix", index=1, needs=[["cancel", .56, 0]])
    e = dict(hist=h, writes=0, trace=[d])
    assert exposure(e, [a, b])["no_gate_with_candidate"] == 1
    e["trace"].append(g)
    assert exposure(e, [a, b])["cue_later"] == 1
    assert exposure(e, [a])["no_other_reference"] == 1
    assert exposure(e, [b])["unaligned"] == 1
    h[2] = ("customer", "Yes")
    assert exposure(e, [a, b])["cue_unseen"] == 1
    h[0] = ("customer", "Cancel #W1 and return my shoes")
    assert exposure(e, [a, b])["cue_at_gate"] == 1
    h[0] = ("customer", "Cancel #W1")
    h[-1] = ("customer", "Also return #W2 ###STOP###")
    assert exposure(e, [a, b])["cue_unseen"] == 1
