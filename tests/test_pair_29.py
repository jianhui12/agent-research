import numpy as np
import pytest
from dav.pair_moments import Menu
from dav.pair_v0927 import spectrum,levels
from dav.pair_v0928 import horizon
from dav.pair_v0929 import envelope,certified,walsh
from test_pair_24 import binary
from test_pair_27 import copies,brute


def test_spectrum():
    x=np.arange(64).reshape(16,4).astype(float)
    assert np.allclose(walsh(walsh(x)),16*x)


@pytest.mark.parametrize('budget',[4,5,6,7])
def test_all_action_bounds(budget):
    for seed in range(20):
        x=binary(seed)
        x.s.budgets.verification_remaining=budget
        m=Menu(x.s,x.law,x.vs)
        a=levels(m,m.n)
        exact=np.array(brute(m,m.n))
        for d in range(1,len(a)):
            lo,hi=envelope(m,spectrum(m),a,d)
            assert np.all((lo<=exact+1e-10)&(exact<=hi+1e-10))
        assert certified(m)[1:]==horizon(m)[1:]


def test_fallback_for_deep_complement():
    m=copies(5,.995,.000001)
    assert certified(m)[0]==pytest.approx(.000071288,abs=1e-12)
    assert m.meta['attempts']==1 and not m.meta.get('proved')


def test_certified_stop():
    m=copies(4,.9,1.)
    assert certified(m)[1]=='stop' and m.meta['proved']==1
