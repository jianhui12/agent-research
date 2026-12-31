"""核对定版图表、示例与正式计分的一致性。"""
import csv
from pathlib import Path

from dav.recur_cross import read


def test_semantic_change():
    values = read("semantics139")
    archive = read("replay138")["models"]
    for model, v in values.items():
        for arm, n in v["frozen"]["counts"].items():
            assert n == archive[model]["counts"][arm][0]
        assert not v["frozen"]["changed"]
        assert set(v["explicit"]["changed"]) < set(v["adopt"]["changed"])
        assert v["explicit"]["net"] == v["frozen"]["net"]
        assert v["adopt"]["net"] == v["frozen"]["net"] + 1
        for x in v.values():
            assert x["net"] == x["counts"]["regret"] - x["counts"]["even"]


def test_example_index():
    raw = read("test126")["results"]
    examples = read("traces138")
    assert set(examples) == set(raw)
    for model, cases in examples.items():
        assert set(cases) == {"win", "loss", "carry", "read"}
        for name, r in cases.items():
            assert r["kind"] == name and 1 <= r["index"] <= 384
            assert raw[model]["rows"][r["index"]-1][1:] == [r["regret"], r["even"]]


def test_figure_source():
    with Path("figure/recur.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [sum(r["panel"] == p for r in rows) for p in "abcd"] == [16, 10, 4, 4]
    names = {"Gemma 2": "gemma2:9b", "Qwen3": "qwen3:8b"}
    counts = read("replay138")["models"]
    plotted = {(names[r["axis"]], r["series"]): int(r["value"]) for r in rows if r["panel"] == "d"}
    assert plotted == {(m, a): counts[m]["counts"][a][0] for m in names.values() for a in ("even", "regret")}
    assert all(float(r["low"]) < float(r["value"]) < float(r["high"])
               for r in rows if r["panel"] == "c")
