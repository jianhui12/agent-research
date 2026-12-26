from dav.pair_v0961 import Posterior


def test_impossible_old_requirement_is_last():
    q=Posterior.__new__(Posterior)
    q.guard=1
    q.jobs={(0,3):.9,(0,2):.1}
    q.good=[1.,.01]
    assert q.rank((0,3))<q.rank((0,2))
