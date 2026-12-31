from dav.stream_dev import run
from dav.stream_pair import Online, Plan


def trigger(a):
    a.begin()
    a.observe({"left": 10}, "V", "change")
    a.observe({"left": 9}, "V", "clear")


def test_witness_takes_every_eligible_start_including_dropout():
    a = Online(Plan(), lambda: .99)
    for event in ("change", "clear", "quit", "unsure"):
        trigger(a)
        a.observe({"left": 8}, "V", event)
    a.begin()
    a.observe({"left": 8}, "V", "change")
    a.observe({"left": 7}, "V", "quit")
    assert a.pairs[2].n == 5 and a.pairs[2].hits == 4
    assert a.pairs[3].n == 0


def test_new_alarm_acts_next_customer_only():
    a = Online(Plan(), lambda: .99)
    for i in range(40):
        trigger(a)
        a.observe({"left": 8}, "V", "change")
        assert a.evidence == 0
        if a.pairs[2].flag:
            assert 2 not in a.hot
            break
    trigger(a)
    assert 2 in a.hot and a.evidence < 1
    a.observe({"left": 8}, "V", "unsure")
    assert a.clears == 1 and a.evidence > 0


def test_pair_does_not_depend_on_old_versions():
    m = run(Plan(sentinel=0., old=False), "late", 1937, 240, Online)
    assert m["controls"] == 0 and sum(m["trials"]) == 0
    assert m["receipt"] == m["writes"] and m["steps"] <= 240*12
