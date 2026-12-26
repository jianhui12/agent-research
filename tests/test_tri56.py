from dav.pair_v0956 import first_check


def test_first_means_different_action_not_score():
    a=(1.,"recover","x")
    assert first_check(a,(2.,"recover","x"),1.,.05)=="same"
    assert first_check(a,(2.,"verify","x"),.05,.05)=="activate"
    assert first_check(a,(2.,"recover","y"),.051,.05)=="wait"
