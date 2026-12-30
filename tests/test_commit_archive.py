"""只读发布的汇总。独立检查分母、校准上界、配对差和修订归因。"""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from dav.commit_bench import ARMS, N_TEST, TEST
from dav.commit_cert import DELTA, LIMIT
from dav.commit_risk import upper


ROOT = Path(__file__).resolve().parents[1]/"docs"/"commit"
DIGESTS = {
    "history50": "e36475eb3ae46187f80b8c1c8ac8b62f06130cab1592ad101788967b32c539f8",
    "fit51": "7a62f9d5a046db6f78e73be3aa0a8c1cbbe5e3f095e64f2dd54f97a9c4b92faf",
    "bench52": "43d835bdb15f003cfa1d91e2e9b1c85d3a60b6e8f030999dbbe98d9d3d4ac598",
    "check52": "addc40dd127a90f1ffadddb7e80334c039a5784e9d1bbed0cc743fe723a607f0",
}


def read(tag):
    raw = (ROOT/(tag+".json")).read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == DIGESTS[tag]
    return json.loads(raw)


def test_frozen_artifacts_and_risk_units():
    assert read("history50")["closure49"]["v49"]["counts"]["harm"] == 7
    assert read("fit51")["training_only"]["once"]["n"] + 884 == 12288
    data, check = read("bench52"), read("check52")
    assert check["bench_sha256"] == DIGESTS["bench52"]
    assert check["fresh"] not in TEST.values()
    assert data["m"] == 159 and data["unmerged"] == 198
    for row in data["decisions"].values():
        if not row["structural"]:
            assert upper(row["k"], row["n"], DELTA/data["m"]) == pytest.approx(row["upper"])
            assert row["upper"] <= LIMIT


@pytest.mark.parametrize("regime", TEST)
def test_all_arms_have_complete_ledgers(regime):
    data = read("bench52")["regimes"][regime]
    audit = read("check52")["attribution"][regime]
    primary = data["overall"]["v52"]
    assert data["forecasts"]["direct_n"] == primary["direct"]
    for a in ARMS:
        row = data["overall"][a]
        assert row["n"] == 3*N_TEST and row["blocked"] == row["stale"] == 0
        assert row["receipt"] == row["writes"] == row["success"] + row["wrong"]
        assert row["direct"]+row["recovered"] == row["writes"]
        assert row["wrong"] <= row["early"]
        for k in row:
            assert sum(x[a][k] for x in data["by_h"].values()) == row[k]
        if a in audit:
            assert sum(audit[a][k] for k in ("before_offer", "on_offer", "after_yes")) == row["recovered"]
        if a != "v52":
            c = data["paired"][a]
            assert c["win"] + c["loss"] + c["tie"] == row["n"]
            assert primary["success"] - row["success"] == c["win"] - c["loss"]
