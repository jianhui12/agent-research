from dav.audit_switch import capture, KEYS, Select, Test as SwitchTest, BASE, induced
from dav.audit_run import stream


def test_products_at_both_null_boundaries():
    for diff, channel in ((.20, "T"), (.40, "V")):
        positive = (1+diff)/2
        capital = 0
        for changed, prob in ((True, positive), (False, 1-positive)):
            proc = SwitchTest()
            proc.current = channel
            proc.record("V", changed, 1)
            capital += (proc.capital+.5)*prob
        assert abs(capital-1) < 1e-12


def test_switch_and_release_leave_authorization_ledger_intact():
    a = Select(BASE, 200, 12, lambda: .1)
    a.book.post(None, "certified")
    for i in range(1, 70):
        a.test.record("V", True, i)
        if a.test.moved:
            break
    assert a.test.current == "V"
    for j in range(i+1, 130):
        a.test.record("T", True, j)
        if a.test.current == "T":
            break
    assert a.test.current == "T" and a.test.moved == [i, j]
    assert a.book.writes == 1 and a.book.left == 12


def test_new_targets_are_not_old_residuals():
    a = Select(BASE, 200, 12, lambda: .1)
    a.h["T"].first = .1
    a.h["T"].add(.1, "new")
    assert a.choose()[0] == "T" and not a.pilot
    a.only_public = True
    assert a.choose()[0] == "V" and a.pilot
    t = stream("induced", 717, 1024, BASE, 128, induced, Select)
    assert t["audits"] <= 128 and t["stale"] == 0


def test_full_horizon_with_no_tail_can_be_summarized():
    m = stream("steady", 9016, 75, BASE, 7, factory=Select)
    r = capture(m, None)
    assert {"pre", "shock", "tail"} <= set(KEYS) <= set(r)
    assert r["tail"] == r["stale"] == r["blocked"] == 0
    assert r["pre"]+r["shock"] == r["success"]
