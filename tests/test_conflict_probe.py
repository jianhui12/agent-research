from itertools import product
from dav.conflict_probe import run


def test_ask_can_help_or_harm():
    assert run("v34",1,"leave",2,10)["ok"] == 1
    assert run("pick34",1,"leave",2,10)["ok"] == 0
    assert run("v34",0,"leave",1,10)["ok"] == 0
    assert run("pick34",0,"leave",1,10)["ok"] == 1


def test_choice_revised_after_disclosure():
    assert run("v34",0,"reverse",3,10)["renewed"] == 1
    assert run("freeze34",0,"reverse",3,10)["ok"] == 0
    for args in product(("solo34","pick34","freeze34","v34"),(0,1),
                        ("leave","correct","reverse"),(1,2,3),(4,6,10)):
        result = run(*args)
        assert result["reason"] in ("ok","stop","late","paused")
