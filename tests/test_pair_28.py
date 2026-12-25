import numpy as np
import pytest
from dav.pair_moments import Menu
from dav.pair_v0927 import solve,spectrum,levels,values
from dav.pair_v0928 import horizon
from test_pair_27 import copies,brute
from test_pair_24 import binary


def test_fifth():
    m=copies(5,.995,.000001)
    assert solve(m,4)[0]==pytest.approx(0)
    assert horizon(m)[0]==pytest.approx(.000071288,abs=1e-12)
    assert np.allclose(values(m,spectrum(m),levels(m,m.n)),brute(m,m.n),atol=1e-12,rtol=0)


@pytest.mark.parametrize('budget',[3,4,5,6,7])
def test_exhaustive(budget):
    for seed in range(10):
        t=binary(seed)
        t.s.budgets.verification_remaining=budget
        m=Menu(t.s,t.law,t.vs)
        got=values(m,spectrum(m),levels(m,m.n))
        assert np.allclose(got,brute(m,m.n),atol=1e-10,rtol=0)
        assert horizon(m)[0]+1e-10>=solve(m,3)[0]
