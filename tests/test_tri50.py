import numpy as np
from dav.pair_v0950 import shortlist


def test_dominance_checks_width_and_success():
    k,_=shortlist(np.array([0.,2.,2.,4.,-1.]),np.array([0.,0.,.5,.9,1.]),
                  np.array([0.,1.,0.,2.,0.]),1,20.,.25)
    assert k.tolist()==[2]
