from copy import deepcopy
import pytest
from dav.relay_verify import read,check


def test_fields():
    d=read("main96")
    assert len(list(check(d,True)))==1008
    assert len(list(check(d,False)))==126
    for field in ("writes","n","used","stale"):
        bad=deepcopy(d)
        next(iter(bad["paired"].values()))[0][d["fields"].index(field)] += 1
        with pytest.raises(AssertionError):
            list(check(bad,False))
