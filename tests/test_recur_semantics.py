from dataclasses import replace
import pytest
from dav.recur_cases import cases
from dav.recur_semantics import label


def test_same_if_version_right():
    for c in cases("test"):
        assert label(c,[0,0,c.mid],"adopt")==c.final
        assert label(c,[0,0,c.mid^(1<<c.field)],"adopt")==c.final


def test_different_referent():
    c=next(cases("test"))
    bit=1<<(1-c.field)
    row=[0,0,c.mid^bit]
    assert label(c,row,"frozen")==c.final
    assert label(replace(c,style=0),row,"explicit")==c.final^bit
    assert label(replace(c,style=1),row,"explicit")==c.final
    with pytest.raises(ValueError):
        label(c,row,"unknown")
