from runpy import run_path
from pathlib import Path

study = run_path(str(Path(__file__).parents[1]/"scripts"/"compare_sources.py"))


def test_complete_grid_and_nested_actions():
    assert len(set(study["CASES"])) == 32
    r = study["compare"](("fork", .12, 4, "both"))
    assert abs(r["free_all"]["gap"]) < 1e-8
    for m in study["MODES"]:
        assert r[m]["gap"] + 1e-8 >= r[m]["regret"] >= -1e-8
    assert r["same_new"]["gap"] + 1e-8 >= max(r[m]["gap"] for m in study["MODES"])
