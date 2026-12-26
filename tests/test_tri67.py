from types import SimpleNamespace as NS
import numpy as np
from dav.pair_v0967 import project,projected
from dav.pair_v0966 import integrate
from test_tri66 import fixture


def test_order_dependence_and_empty_separator():
    law=NS(axes=("z","u","y"),mass=np.array([.25,0,.25,0,0,.25,0,.25]))
    p=project(law,{"zz":{"z":.4}},{"y"})
    assert p.axes==("z","y") and np.allclose(p.mass,[.5,0,0,.5])
    assert np.allclose(project(law,{},set()).mass,[1.])
    assert project(law,{},set(law.axes)) is law


def test_projection_preserves_every_prefix():
    for r in (0.,.3,1.):
        for s in (0.,.8,1.):
            for h in (0.,.4,1.):
                law=fixture(r,s,h)
                for k in range(4):
                    assert np.allclose(projected(law,1,2,k),integrate(law,1,2,k))
