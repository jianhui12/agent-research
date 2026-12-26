from types import SimpleNamespace as NS
import numpy as np
from dav.pair_v0946 import unpriced


def test_raw_stop_gate_without_mutating_posterior():
    law=NS(g=np.array([[0.,-.1]]),damage=np.array([[0.,.2]]),mass=np.ones(1),
           c=NS(lambda_v=.25),old=np.array([1.]),sources=[None,"A"])
    m=NS(s=NS(budgets=NS(verification_remaining=0)),law=law,vs=[])
    assert unpriced(m)==(.1,"recover","A")
    assert law.g[0,1]==-.1
