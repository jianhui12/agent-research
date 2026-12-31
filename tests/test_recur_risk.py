from random import Random
from dav.recur_risk import once,probability
import pytest


def test_all_or_none():
    assert once(Random(2),48,24,(4,),0,0)==(1,48,24)
    assert once(Random(2),48,48,(4,),0,1)==(0,0,1)
    assert once(Random(2),48,48,(0,1),2,1)==(1,2,4)
    assert once(Random(2),48,0,(0,),0,1)==(1,48,0)


def test_intervals():
    assert probability(0,200)[1]==pytest.approx(0)
    assert probability(200,200)[2]==pytest.approx(1)
    for v in range(1,20):
        mid,lo,hi=probability(v,20)
        assert lo<mid<hi
