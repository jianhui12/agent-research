"""从逐流记录核对汇总、置信区间、样本数、重放和图件。"""
from hashlib import sha256
import json
from pathlib import Path

import pytest

from dav.stream_hold import CASES, REPS, N, interval

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"docs"/"stream"
DIGEST = {
    "ident59": "6c32b5d1e00f243dce533b8e3a2034edb7c22a3339c141cdc3b46ba492155eba",
    "math60": "07dbb7c74b07474d2721babb6daeb141da38ca6c7047969259a06fb5ec7d7889",
    "dev61": "ee755f15479b2a79a58f20b3ee52670eea3896a4c48bf8eee839d4a71c946a36",
    "pair62": "b076d505124c6fbf3f13bda9f8af756add52db783023e449570aac9e21a85ccf",
    "hold63": "6934fe92d9f93d2586b254bc5099fe2d96d96bea26bd5f74573519e501d9a6db",
    "recover64": "e3c32a208df18bf192058a648b192f439b2051416b4d144ad2e47efbfa519f11",
    "trace64": "ac8fc38bad2a6d7f4acc85dd3db54b277158bed164c653af9cc6c4bfff217a91"
}


@pytest.mark.parametrize("name", DIGEST)
def test_frozen_bytes(name):
    assert sha256((DATA/(name+".json")).read_bytes()).hexdigest() == DIGEST[name]


def read(name):
    return json.loads((DATA/(name+".json")).read_text(encoding="utf-8"))


def test_offline_ledgers():
    d = read("hold63")
    count = 0
    for c, cell in d["cells"].items():
        assert len(d["monitors"][c]) == REPS
        for arm, info in cell.items():
            s = dict(zip(d["keys"], info["total"], strict=True))
            count += len(info["raw"])*N
            for i, k in enumerate(d["raw_keys"]):
                assert sum(row[i] for row in info["raw"]) == s[k]
            assert s["writes"] == s["receipt"] == s["success"]+s["wrong"]
            assert s["stale"] == s["blocked"] == 0
            assert s["joint_cap"] <= min(s["step_cap"], s["wrong_cap"]) <= s["success"]
            if arm != "free":
                assert info["floor"] >= 0
    assert count == 5_603_328


def test_intervals_from_paired_blocks():
    d = read("hold63")
    for arm, intervals in d["intervals"].items():
        for j, name in enumerate(d["raw_keys"]):
            diff = [100*sum(d["cells"][case]["both"]["raw"][k][j]-
                        d["cells"][case][arm]["raw"][k][j] for case in CASES[:-1])/(6*N)
                    for k in range(REPS)]
            assert intervals[name] == pytest.approx(interval(diff), abs=1.1e-6)


def test_different_engine():
    data = read("recover64")["data"]
    assert sum(len(rows)*N for cell in data.values() for rows in cell.values()) == 1_671_168
    for groups in data.values():
        for rows in groups.values():
            assert len(rows) == REPS and all(r[0]+r[1] == r[2] for r in rows)


def test_trace_is_not_new_data():
    d, t = read("hold63"), read("trace64")
    assert t["total"] == 96 and t["first"] == len(t["detail"]) == sum(
        d["cells"][c]["both"]["violations"] for c in CASES[:-1])
    assert t["start"]+sum(d["cells"][c]["both"]["total"][d["keys"].index("below")]
                          for c in CASES[:-1]) == 96
