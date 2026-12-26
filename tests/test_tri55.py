from types import SimpleNamespace as NS
import numpy as np
from dav.pair_v0955 import reserve,exposure


def test_reserve_and_label_contingent_price():
    use,left=reserve(.25,1.,.85)
    assert use and not reserve(left,1.,.85)[0]
    m=NS(law=NS(wide=[0.,4.]),b=np.array([[.25,.75]]),
         side=np.array([[[0.,3.],[0.,-1.]]]))
    assert exposure(m,[0.,1.],[2.])==1.
