from dav.pair_v0942 import possible


def test_screen_only_on_exact_whole_fees():
    assert not possible([1.,1,1],2)
    assert possible([1.,1],2)
    assert possible([.1,.2],.3)
    assert possible([.5,2],2)
    assert possible([0,0],0)
