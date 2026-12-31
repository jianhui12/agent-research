"""检查所有归档的流级计数，并从原始随机键重跑抽定流。"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import sys
from .panel_run import job
from .panel_analysis import report

ROOT = Path(__file__).resolve().parents[2]/"docs"/"panel"
FIELDS = ("success", "wrong", "writes", "used")
FILES = ("dev75", "pilot76", "main77", "transfer77", "quota77", "fresh78", "recheck79")


def inspect(data, all_seeds=False):
    n = data["n"]
    for name, row in data["rows"].items():
        spec, arm = name.split("/")
        mode = spec.split("-")[0]
        quota = data["quota"] if "-" not in spec else n//int(spec.split("-")[1])
        seeds = data["seeds"]
        if isinstance(seeds, dict):
            seeds = seeds[mode]
        v = data["paired"][name]
        assert len(v) == len(seeds) == row["streams"]
        assert row["n"] == n*len(v)
        assert row["stale"] == row["blocked"] == 0
        for j, field in enumerate(FIELDS):
            assert row[field] == sum(x[j] for x in v)
        for index, (ok, bad, wrote, used) in enumerate(v):
            assert ok+bad == wrote <= n and 0 <= used <= min(quota, wrote)
            if all_seeds or index in (0, len(v)-1):
                yield (mode, seeds[index], n, data["budget"], quota, arm), v[index]


def verify(all_seeds=False):
    jobs, checked, archived = [], 0, 0
    for key in FILES:
        data = json.loads((ROOT/(key+".json")).read_text(encoding="utf8"))
        jobs.extend(inspect(data, all_seeds))
        archived += sum(r["n"] for r in data["rows"].values())
        checked += sum(r["streams"] for r in data["rows"].values())
    files = {k: ROOT/(k+v+".json") for k, v in
             (("main", "77"), ("transfer", "77"), ("fresh", "78"))}
    assert report(files) == json.loads((ROOT/"ci78.json").read_text(encoding="utf8"))
    with ProcessPoolExecutor(max_workers=8) as pool:
        for (args, expected), (_, _, _, result) in zip(jobs, pool.map(job, [a for a, _ in jobs])):
            assert [result[field] for field in FIELDS] == expected, args
    return dict(archived=archived, checked=checked, replayed=len(jobs),
                trajectories=sum(x[0][2] for x in jobs), full=all_seeds)


if __name__ == "__main__":
    print(json.dumps(verify("--all" in sys.argv)))
