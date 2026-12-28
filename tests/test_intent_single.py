from dav.intent_single import single
import pytest


def test_new_single_only():
    choices = {k: {k+str(i):[i] for i in range(6)} for k in
               ("modify","cancel","exchange","return","multi")}
    old = {"smoke":[{"group":"exchange0"}], "dev":[{"group":"return0"}]}
    p = single(choices, old)
    used = {r["group"] for panel in p.values() for r in panel}
    assert len(used) == 13 and len(p["dev"]) == 12
    assert not used & {"exchange0","return0"} and all(not u.startswith("multi") for u in used)
    choices["modify"] = {}
    with pytest.raises(ValueError):
        single(choices, old)
