"""校验冻结字节、独立样本、配对效应和图表。"""
import csv
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from dav.audit_prompt import interval
from dav.audit_hold import N, REPS, BUDGETS

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"docs"/"audit"
HASHES = {
    "ident65": "56cfa65672e09e811fc5f566cc5bfa14609c903a0e625b41e83035a67aadeece",
    "price66": "fe6c0040655d66d01ca9515c745553738df43b47632728bfe5bb82b85c9a7bab",
    "prompt67": "e592b35de07eeaa7591c7978ce0049c05cc2729801df9021e7b7bb41e345b04b",
    "dev68": "f57b1e2ca6d34ecd3d084e3e0fbee4328aafa10d96a04e8f5c815f33678954d8",
    "cal69": "db0683db0d3c1c4cccbd74a4b1cb5cf933f64a5e8b98092eab391bafb2a299bb",
    "main70": "b84d6f1f99430a75ff994197e1595caaceb923e61e528126a6071eae4608dbdb",
    "alt70": "887a3ee1689bd7757524a9a2ed6938726747d9b18fd108c44f818abafb01f00f",
    "sweep70": "7053964815a83302b25b68bb5bb87c87c859c9d5e6e7db9c48512b311cf770a5",
    "band71": "2d717eaa5e973c718add9a06ebc0aa9cfe24f7ceffeb1de3a8378555af50bc14",
    "switch72": "ac75982476dfe50729a94c9c64c4bbb5d655d1b3866dd74defd66e7a26472cde"
}


def read(stem):
    return json.loads((DATA/(stem+".json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize("stem", HASHES)
def test_bytes(stem):
    assert sha256((DATA/(stem+".json")).read_bytes()).hexdigest() == HASHES[stem]


def test_held_out_trials():
    total = 0
    for label in ("main70", "alt70", "sweep70"):
        d = read(label)
        for c, groups in d["cells"].items():
            limit = int(c) if label == "sweep70" else 1024
            for a, row in groups.items():
                s = dict(zip(d["keys"], row["total"], strict=True))
                assert s["writes"] == s["success"]+s["wrong"]
                assert s["stale"] == s["blocked"] == 0
                assert s["limited"] <= s["success"]
                records = row["records"]
                total += N*len(records)
                assert len(records) == REPS
                for i, key in enumerate(d["raw"]):
                    assert sum(z[i] for z in records) == pytest.approx(s[key], abs=1.1e-5)
                assert all(z[4] <= limit for z in records)
                if a != "free":
                    assert row["floor"] >= 0
    assert total == 12_976_128


def test_v70_pairing_and_replay():
    d = read("main70")
    band = read("band71")["rows"]
    for i, cell in enumerate(d["cells"].values()):
        for k, row in enumerate(cell["dav"]["records"]):
            assert row[5:] == band[REPS*i+k][1:4]
    for a, table in d["total"].items():
        for key, target in table.items():
            col = d["raw"].index(key)
            vals = [100*sum(c["dav"]["records"][k][col]-c[a]["records"][k][col]
                            for c in d["cells"].values())/(6*N) for k in range(REPS)]
            assert interval(vals) == pytest.approx(target, abs=1.1e-6)


def test_new_confirmation():
    d = read("switch72")
    count = 0
    for arms in d["data"].values():
        for a, row in arms.items():
            t = dict(zip(d["keys"], row["total"], strict=True))
            count += N*len(row["raw"])
            assert t["writes"] == t["success"]+t["wrong"]
            assert t["audits"] <= REPS*1024 and not t["stale"]+t["blocked"]
            for j, key in enumerate(("success", "wrong", "limited")):
                assert t[key] == sum(r[j] for r in row["raw"])
            assert t["success"] == t["pre"]+t["shock"]+t["tail"]
    assert count == 6_553_600



def test_figure_values():
    with (ROOT/"figure"/"audit.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))[1:]
    assert len(rows) == 26
    for panel, k, name, numerator, n, pct, lo, hi in rows:
        if panel == "c":
            d = read("sweep70")
            assert int(n) == REPS*N
            assert int(numerator) == d["cells"][k]["dav"]["total"][d["keys"].index(name)]
            assert float(pct) == pytest.approx(100*int(numerator)/int(n))
        else:
            if panel == "a":
                target = read("prompt67")["cases"][k]["diff"][name]
            elif panel == "b":
                target = read("main70")["total"][k][name]
            else:
                assert panel == "d"
                target = read("switch72")["diffs"]["dav"][k][name]
            assert list(map(float, (pct, lo, hi))) == target
    assert ElementTree.parse(ROOT/"figure"/"audit.svg").getroot().tag.endswith("svg")
