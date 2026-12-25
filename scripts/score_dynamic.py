"""Evaluate the dynamic shortlist against the saved v0.9.8 oracle tables."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from compare_sources import CASES, build, key
from dav.dynamic_sources import DynamicPlanner
from dav.parent_sources import ParentPlanner


def evaluate(ref, old, parent=False):
    s, c = build(ref["case"])
    planner = ParentPlanner(c) if parent else DynamicPlanner(c)
    start = perf_counter()
    d = planner.decide(s)
    elapsed = perf_counter()-start
    e = getattr(d, "recheck", None)
    gain = e.blind_gain + e.information_gain if e else 0.
    if old["pair"]["source"] != (e.source if e else None):
        raise AssertionError("root comparison changed")
    if gain < old["same"]["gain"]-1e-8 or gain > old["all"]["gain"]+1e-8:
        raise AssertionError("continuation outside same/all bounds")
    if e and len(e.sources) > 2:
        raise AssertionError("source cap exceeded")
    return dict(case=ref["case"], action=key(d), seconds=elapsed, gain=gain,
                regret=ref["oracle"][key(d)]-ref["optimum"], replays=d.recovery_replays,
                parent=getattr(e, "parent", None), screened=e.screened if e else None, sources=e.sources if e else ())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("reference", "scores", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--parent", action="store_true")
    args = parser.parse_args()
    def read(path):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if [tuple(r["case"]) for r in rows] != CASES:
            raise ValueError("missing or mismatched reference states")
        return rows
    ref, old = read(args.reference), read(args.scores)
    with args.output.open("x", encoding="utf-8") as f:
        for a, b in zip(ref, old, strict=True):
            print(json.dumps(evaluate(a, b, args.parent), allow_nan=False), file=f, flush=True)
