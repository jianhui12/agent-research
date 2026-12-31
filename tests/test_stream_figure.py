"""核对提交的图表数值和冻结的轨迹汇总，服务器无需 Matplotlib。"""
import csv
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).resolve().parents[1]


def data(name):
    return json.loads((ROOT/"docs"/"stream"/(name+".json")).read_text(encoding="utf-8"))


def test_report_figure_uses_archived_counts():
    hold = data("hold63")
    trace = data("trace64")
    second = data("recover64")
    file = ROOT/"figure"/"stream.csv"
    with file.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))[1:]
    assert len(rows) == 21
    for panel, arm, metric, count, n, pct, lo, hi in rows:
        if panel == "a":
            assert list(map(float, (pct, lo, hi))) == hold["intervals"][arm]["success"]
        elif panel == "b":
            cell = hold["cells"][arm]
            net = cell["both"]["total"][0]-cell["two"]["total"][0]
            assert float(pct) == pytest.approx(100*net/(hold["n"]*hold["repetitions"]))
        elif panel == "c":
            peak = trace["detail"][arm]["peak"]
            assert int(n) == peak[1] and float(count) == peak[4 if metric == "upper" else 2]
        else:
            assert panel == "d" and int(n) == 16*2560
            assert int(count) == sum(row[second["keys"].index("tail_ok")]
                                     for row in second["data"]["return"][arm])
            assert float(pct) == pytest.approx(100*int(count)/int(n))
    assert ElementTree.parse(ROOT/"figure"/"stream.svg").getroot().tag.endswith("svg")
