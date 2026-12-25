"""Reuse stored V1R2 values. No repeated oracle search or latent labels."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from compare_sources import CASES, build, key
from dav.joint_recheck import RecheckPlanner
from dav.source_reselection import SourcePlanner


def evaluate(row):
    s, c = build(row["case"])
    out = {"case": row["case"]}
    for mode, planner in (("same", RecheckPlanner(c)), ("pair", SourcePlanner(c)),
                          ("all", SourcePlanner(c, mode="all"))):
        start = perf_counter()
        d = planner.decide(s)
        elapsed = perf_counter()-start
        e = getattr(d, "recheck", None)
        out[mode] = dict(action=key(d), seconds=elapsed, replays=d.recovery_replays,
                         regret=row["oracle"][key(d)] - row["optimum"],
                         source=e.source if e else None,
                         gain=e.blind_gain + e.information_gain if e else 0.)
    if out["same"]["action"] != row["v097"]["action"]:
        raise AssertionError("v0.9.7 first action changed")
    if len({out[m]["source"] for m in ("same", "pair", "all")}) != 1:
        raise AssertionError("inconsistent root decisions")
    if (out["same"]["gain"] > out["pair"]["gain"] + 1e-8 or
            out["pair"]["gain"] > out["all"]["gain"] + 1e-8):
        raise AssertionError("non-nested post-commit values")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if [tuple(r["case"]) for r in rows] != CASES:
        raise ValueError("missing or mismatched reference states")
    with args.output.open("x", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(evaluate(row), allow_nan=False), file=f, flush=True)
