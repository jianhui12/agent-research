from types import SimpleNamespace as NS
from dav.pair_v0970 import fits,suffix_stats


def test_path_cap_and_pair_reconstruction():
    assert fits((.04,0.),(.04,.5),(.05,1.))==(False,True)
    r=[NS(transaction_status="rolled_back")]*3
    d=suffix_stats(dict(error=60,blocked=0),[0,5,55],r)
    assert d["rb_loss"]==1 and d["anchor_amount"]==60
    d=suffix_stats(dict(error=0,blocked=0),[0,5,-5],r)
    assert not d["anchor_loss"] and d["anchor_amount"]==0
