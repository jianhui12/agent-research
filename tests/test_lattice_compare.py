import pytest

from dav.lattice_compare import first_form, holm


def test_requires_identical_payload_and_history_before_prompt():
    user=("customer","Please change it")
    x=[user,("agent","first")]
    y=[user,("agent","second")]
    def issued(form, token="a", version=1):
        return {1:dict(t=dict(scope=dict(v=version),form=form),token=token,renewed=False)}
    assert first_form(x,y,issued("f"),issued("g"))==1
    assert first_form(x,y,issued("f"),issued("f")) is None
    assert first_form(x,y,issued("f"),issued("g","b")) is None
    assert first_form(x,y,issued("f"),issued("g",version=2)) is None
    assert first_form(x,[("customer","Other"),y[1]],issued("f"),issued("g")) is None
    assert first_form(x,x,issued("f"),issued("g")) is None


def test_holm_running_maximum():
    assert holm(dict(A=.011,B=.91,C=.01))==pytest.approx(dict(A=.03,B=.91,C=.03))
    assert holm(dict(A=.51,B=.76))==dict(A=1.,B=1.)
