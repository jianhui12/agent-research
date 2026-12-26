from itertools import product
import numpy as np
from dav.pair_v0949 import split


def test_split_event_enumeration_and_containment():
    for t,p,q,c,d in product([0,1],[.2,.8],[.3,.9],[.4,.6],[.1,.8]):
        for j in (min(c,d),c*d):
            l,h=split(t,p,q,c,d,j)
            actual=(c-j)*p*(1-t)+(d-j)*t*(1-q)+j*p*(1-q)
            x,y=c*p+(1-c)*t,d*q+(1-d)*t
            assert max(x-y,0)-1e-10<=l<=actual+1e-10
            assert actual-1e-10<=h<=min(x,1-y)+1e-10
    assert np.allclose(split(0,1,1,.6,.8,.6),(0,0))
