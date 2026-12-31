from dav.stream_recover import Cycle, check


def test_release_after_positive_evidence_resets_only_detectors():
    a = Cycle(lambda: .99)
    original = a.guard
    original.structural(3)
    for key in (2, 3):
        a.alarms[key].flag = 1
    for _ in range(100):
        a.begin()
        a.observe(dict(left=9), "V", "change")
        a.observe(dict(left=8), "C", "fixed")
        if a.up.flag:
            break
    assert a.up.flag and not a.stops
    a.begin()
    assert len(a.stops) == 1 and a.guard is original and a.guard.writes == 1
    assert not a.hot and not a.armed and a.up.alpha == .05/6
    assert a.up.n == 0 and a.pairs[2].n == 0


def test_absence_of_contradictions_does_not_release():
    a = Cycle(lambda: .99)
    for key in (2, 3, 4):
        a.pairs[key].flag = 1
    for _ in range(100):
        a.begin()
    assert not a.armed and not a.stops and len(a.hot) == 3


def test_separate_runner_is_repeatable():
    for arm in ("both", "watch", "restart", "pair"):
        row = check("return", 5550, arm, 92)
        assert row == check("return", 5550, arm, 92)
        assert row[0]+row[1] == row[2]
