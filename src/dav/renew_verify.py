"""全流计数核对。默认按场景和策略重放首尾两流，--all 复算所有归档字段。"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from .renew_run import run_one
from .renew_same import verify_prefix
from .renew_stats import report


ROOT = Path(__file__).resolve().parents[2]/"docs"/"renew"
FILES = ("dev83", "pilot84", "main85", "handoff86", "cost87", "same88")


def select(d, full=False):
    positions = {v: j for j, v in enumerate(d["fields"])}
    for key, rows in d["paired"].items():
        name, arm = key.split("/")
        seeds = d["seeds"][name]
        stats = d["rows"][key]
        assert len(rows) == stats["streams"] == len(seeds)
        assert stats["n"] == len(seeds)*d["n"]
        assert stats["stale"] == stats["blocked"] == 0
        for field, j in positions.items():
            assert sum(r[j] for r in rows) == stats.get(field, 0), (key, field)
        for i, (seed, r) in enumerate(zip(seeds, rows)):
            expected = {field: r[j] for field, j in positions.items()}
            assert expected["success"]+expected["wrong"] == expected["writes"] <= d["n"]
            assert expected["used"] <= (3*d["quota"]//4 if arm == "trim" else d["quota"])
            if full or i in (0, len(rows)-1):
                yield (name, seed, d["n"], d["quota"], arm), expected


def verify(full=False):
    jobs, streams, episodes, all_keys = [], 0, 0, set()
    for k in FILES:
        d = json.loads((ROOT/(k+".json")).read_text(encoding="utf8"))
        if k == "same88":
            assert verify_prefix(d) == d["matched"]
        jobs.extend(select(d, full))
        for seeds in d["seeds"].values():
            for seed in seeds:
                assert seed not in all_keys
                all_keys.add(seed)
        streams += sum(r["streams"] for r in d["rows"].values())
        episodes += sum(r["n"] for r in d["rows"].values())
    with ProcessPoolExecutor(max_workers=8) as pool:
        for (args, expected), row in zip(jobs, pool.map(run_one, [j[0] for j in jobs])):
            for field, v in expected.items():
                assert row.get(field, 0) == v, (args, field, row.get(field), v)
    assert report([ROOT/(k+".json") for k in FILES[2:5]]) == json.loads(
        (ROOT/"stats87.json").read_text(encoding="utf8"))
    return dict(full=full, streams=streams, trajectories=episodes, keys=len(all_keys),
                replayed=len(jobs), episodes=sum(j[0][2] for j in jobs))


if __name__ == "__main__":
    print(json.dumps(verify("--all" in sys.argv), sort_keys=True, separators=(",", ":")))
