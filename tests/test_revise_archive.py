"""发布结果的跨阶段核对。固定文件摘要，检查统计分母和约束。"""
from hashlib import sha256
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]/"docs"/"revise"
DIGESTS = {
    "ident53": "2cc0e4508457eaf3b6fca1d8ec605d263eb4e574e1357a2b8479de75d514ac3a",
    "graph54": "70a21658f8d25ed3a5c213dddccfbfa30b6f771055f28b2fe9b4e5cef605ad65",
    "bench55": "d949a2343a6456245ef71197c250d5ba89df6886fa7f12ff9c747cde6cc16601",
    "moving56": "6e2dd23a6670ee6e7fea3ac8ae40d899987725e8461831e49e6476cacea12717",
    "envelope57": "015e57a104c4e38d1d9d77b2de8d2e8c8b2fe07b8137fa05d45c8f6e72d379a4",
    "calibration58": "fc0274c27262e149ee6277dc11d3ebe185a71503a9346f3cba994448847bb23c",
}


def read(tag):
    raw = (ROOT/(tag+".json")).read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == DIGESTS[tag]
    return json.loads(raw)


def ledger(arms, n):
    for row in arms.values():
        assert row["n"] == n and row["stale"] == row["blocked"] == 0
        assert row["success"] + row["wrong"] == row["writes"]
        assert row["wrong"] <= row["early"]
        assert row["multi_ok"] <= min(row["multi"], row["success"])


def paired(p, batches, label, reference):
    n = sum(t[label]["n"] for t in batches)
    gain = sum(t[label]["success"] - t[reference]["success"] for t in batches)
    assert p["win"]+p["loss"]+p["tie"] == n
    assert p["win"]-p["loss"] == gain
    assert p["delta"] == pytest.approx(gain/n)
    assert p["ci"][0] <= gain/n <= p["ci"][1]


def test_initial_calculations_and_game():
    assert read("ident53")["rows"][2]["floor"] == "1/17"
    assert read("graph54")["9/1"]["nodes"] == 13896
    d = read("bench55")
    for sol in d["solver"].values():
        assert abs(sol["upper"]-sol["lower"]) <= 1e-8
    for x in d["results"].values():
        ledger(x["overall"], 24576)
    paired(d["main"], [d["results"][m]["overall"] for m in ("base", "flip", "quiet")],
           "v55", "two")


def test_moving_target_and_latest_approval():
    d = read("moving56")
    rows = []
    for block in d["results"].values():
        for z in block["groups"].values():
            arms = z["arms"]
            ledger(arms, 12288)
            assert arms["v56"]["amended_ok"] == arms["v56"]["success"]-arms["freeze"]["success"]
            assert arms["v56"]["double_ok"] <= arms["v56"]["amended_ok"]
            rows.append(arms)
    paired(d["aggregate"], rows, "v56", "reactive")
    assert abs(d["certificate"]["gap"]) <= 1e-8


@pytest.mark.parametrize("tag,a,ref", [("envelope57", "v57", "intercept"),
                                       ("calibration58", "v58", "fixed")])
def test_public_channel_interventions(tag, a, ref):
    data = read(tag)
    rows = []
    for family in data["results"].values():
        for group in family.values():
            ledger(group["arms"], 6144)
            rows.append(group["arms"])
            paired(group["paired"], rows[-1:], a, ref)
            if a == "v57":
                assert group["exact"][a]["max_write"] <= .10+1e-10
                assert group["exact"][a]["max_approval"] <= .20+1e-10
    paired(data["main"], rows, a, ref)


def test_customer_keys_disjoint():
    keys = list(read("bench55")["seeds"].values())
    keys += [x["seed"] for b in read("moving56")["results"].values()
             for x in b["groups"].values()]
    for tag in ("envelope57", "calibration58"):
        keys += [x["seed"] for b in read(tag)["results"].values() for x in b.values()]
    keys += [x["seed"] for x in read("calibration58")["pilots"].values()]
    assert len(keys) == len(set(keys)) == 6+9+16+16+16
