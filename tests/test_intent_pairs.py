from dav.intent_pairs import compare, stage
from dav.intent_probe import prefix, draft
from dav.intent_scope import ticket
from dav.tx_policy import key


def episode(form, reply, write=False, text=None):
    h = prefix()
    if text:
        h[0] = ("customer", text)
    a, i = draft(h), len(h)
    t = ticket(h, a, form)
    trace = [dict(kind="candidate",source="plan",index=i,action=a),
             dict(kind="disclose",index=i,form=form,version=t["scope"])]
    hist = h+[("agent",t["ask"]),("customer",reply)]
    if write:
        hist += [("agent",a),("tool","ok")]
    return dict(hist=hist,trace=trace,writes=int(write),y=int(write))


def test_only_identical_prefix_and_distinct_copy():
    brief = episode("brief","Yes.",True)
    full = episode("full","Yes. ###STOP###")
    c = compare(brief,full,{key(draft(prefix()))})
    assert c["paired"] == c["brief_only_agreed"] == c["brief_accepted"] == c["exact"] == 1
    assert c["long_only_stop"] == 1 and c["long_accepted"] == 0
    assert c["brief_chars"] < c["long_chars"]
    assert not compare(brief,brief,set())["paired"]
    assert not compare(brief,episode("full","Yes.", text="Return shirt."),set())["paired"]
    assert not compare(brief,dict(full,hist=prefix()),set())["paired"]
    ref = key(draft(prefix()))
    assert stage(brief,ref) == "success"
    assert stage(full,ref) == "stop_at_exact"
    assert stage(full,"other") == "no_exact_candidate"
    assert stage(dict(brief,y=0),ref) == "correct_write_no_reward"
