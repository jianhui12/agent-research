import pytest
from dav.pair_v0954 import cap


def test_terminal_success_floor_charges_first_step_only():
    assert cap(9.,1.,40.,0)==.2
    assert cap(61.,1.,40.,2)==1.
    assert cap(1.,1.,40.,1)>0
    with pytest.raises(ArithmeticError):
        cap(1.,2.,40.,1)
