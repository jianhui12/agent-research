import numpy as np
import pytest
from dav.pair_v0952 import compose


def test_group_success_is_conditional_on_remaining_targets():
    ok={"x":np.array([0.,0.]),"y":np.array([0.,1.])}
    cov=[set(),{"x"},{"y"}]
    p={1:.8,2:.75}
    assert np.allclose(compose(ok,cov,p,(1,)),[0,.8])
    assert np.allclose(compose(ok,cov,p,(1,2)),[.6,.6])
    with pytest.raises(ValueError):
        compose(ok,cov,p,(1,1))
