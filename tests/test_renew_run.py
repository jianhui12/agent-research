import pytest
from dav.renew_run import Archive, run_one, Tail, session
from dav.renew_bound import Certificate
from dav.panel_agent import Agent
from dav.panel_world import World, Law


@pytest.mark.parametrize("arm", ["base", "retro", "tail", "full", "legacy", "common", "broken"])
def test_repro(arm):
    args = ("normal", 913, 512, 8, arm)
    row = run_one(args)
    assert row == run_one(args)
    assert row["used"] <= 8 and row["steps"] <= 512*12


def test_stop_without_evidence():
    assert run_one(("cold", 91, 3800, 64, "base"))["writes"] == 554
    found = run_one(("cold", 91, 3800, 64, "retro"))
    assert found["renewals"] and found["old"] and found["writes"] > 554


def test_archive_reuse_and_time():
    a = Archive(901)
    c = Certificate()
    for i in range(15):
        c.write()
        a.rows.append((i, 0, False))
    a.draw(10, 3, c.batch(6))
    assert a.due(12) is None
    c.settle(a.due(13)[1], 0)
    a.draw(14, 1, c.renew(9, .01))
    c.settle(a.due(15)[1], 0)
    assert len(a.seen) == c.known == 15


def test_nonexecuting_probe():
    law = Law(old=(1., 0., 0., 0.), fresh=0, quit=0, amend=0, false=(0., 0.),
              slow=(0., 0.), dropout=(0., 0.))
    w = World(0, 1, law, 12)
    r, label = session(w, Agent("cautious", 100, 20), 0, 12, True)
    assert not r["writes"] and not w.view()["written"] and label == 0


def test_tail():
    t = Tail()
    t.update(10, True)
    assert not t.locked
    t.update(20, True)
    assert t.locked
    for i in range(8):
        t.probe(50+i*56, False)
    assert not t.locked
