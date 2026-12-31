from dav.panel_analysis import compare


def test_pairing():
    data = {"rows": {}, "paired": {}}
    for group in ("x", "y"):
        for arm, raw in (("a", [8, 5]), ("b", [7, 4])):
            tag = group+"/"+arm
            data["rows"][tag] = {"success": sum(raw), "n": 20, "wrong": 0,
                                "writes": sum(raw), "used": 0}
            data["paired"][tag] = [[v, 0, v, 0] for v in raw]
    assert compare(data, ["x", "y"], "a", "b", 100) == dict(
        delta=10., low=10., high=10., wins=4, ties=0, wrong_delta=0)
