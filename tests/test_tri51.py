import numpy as np
from dav.pair_v0951 import shared_upper


def test_common_requirement_and_product_bound():
    p=np.array([.4,0.,.8])
    q=np.array([.6,0.,.4])
    assert np.allclose(shared_upper(p,q,.8),[.1,0.,.4])
    assert (shared_upper(p,q,.8)<=shared_upper(p,q,1)).all()
    assert not shared_upper(0*p,0*q,0).any()
