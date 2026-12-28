from dav.intent_chain import cues, novel, trajectory, vocabulary
from dav.intent_probe import prefix, draft, GIFT
from dav.op_policy import say


def test_literal_cue_only_counts_new_customer_terms():
    h = prefix()
    target = draft(h+[("customer", "Also pants and "+GIFT)])
    vocab = vocabulary(h, [target])
    assert not novel(h, "The shirt on #W1.", vocab)
    assert novel(h, "The pants too, to "+GIFT, vocab) == {("name","pants"), ("payment",GIFT)}
    assert not novel(h, "The underpants only.", vocab)


def test_prefix_match_is_required():
    h = prefix()
    refs = [draft(h+[("customer", "Pants")])]
    e = dict(hist=h+[("agent",say("Which items?")), ("customer","Pants too")], y=1,
             trace=[dict(index=len(h),kind="scope_ask")])
    d = dict(hist=h+[("agent",say("Confirm shirt?")), ("customer","Yes")], y=0)
    c = cues(e, d, refs)
    assert c["only_ask"] == c["only_ask_net"] == c["new"] == 1
    assert cues(e, dict(d,hist=d["hist"][2:]), refs)["same_prefix"] == 0


def test_strict_same_multiplicity_and_direct_path():
    h = prefix()
    a = draft(h)
    i = len(h)
    trace = [dict(kind="candidate",source="plan",index=i,action=a),
             dict(kind="repaired",index=i), dict(kind="disclose",index=i)]
    e = dict(hist=h+[("agent",say("Please confirm")),("customer","Yes"),("agent",a),("tool","ok")],
             trace=trace, y=1, writes=1)
    c = trajectory(e,[a])
    assert c["ok_repaired_directly"] == c["repair_accepted_correct"] == c["strict"] == 1
    assert trajectory(e,[a,a])["strict"] == 0
    assert trajectory(dict(e,hist=h,writes=0),[a])["strict"] == 0
    trace[-1] = dict(kind="redisclose",index=i,changed=["items"])
    c = trajectory(e,[a])
    assert c["renewed_accepted"] == c["renewed_exact"] == c["renewed_changed_goods"] == 1
