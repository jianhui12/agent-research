"""Replay the 32 saved V1R2 states without solving the oracle again."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from compare_sources import CASES, build, key
from dav.boundary_search import BoundaryPlanner


def evaluate(ref):
    s,c = build(ref["case"])
    q = ref["oracle"]
    result = {"case":ref["case"]}
    for mode in ("tail","single","fixed","near","safe"):
        p = BoundaryPlanner(c,rule=mode)
        start = perf_counter()
        d = p.decide(s)
        elapsed = perf_counter()-start
        e = getattr(d, "boundary", None)
        row = dict(action=key(d), regret=q[key(d)]-ref["optimum"],
                   seconds=elapsed, replays=d.recovery_replays, boundary=e)
        if e and "options" in e:
            for v, cost, _, _ in e["options"]:
                if cost < q["verify/"+v] - 1e-8:
                    raise AssertionError("verification estimate beats exact V1R2")
            if e["q_recover"] < q["recover/"+d.paths["source"]] - 1e-8:
                raise AssertionError("recovery estimate beats exact V1R2")
            if e["q_verify"] > d.paths["q_verify"] + 1e-8:
                raise AssertionError("verification lost a feasible plan")
            if mode == "safe" and not e["veto"] and key(d) != result["near"]["action"]:
                raise AssertionError("unexplained decision change")
        result[mode] = row
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reference",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    refs = [json.loads(line) for line in args.reference.read_text().splitlines()]
    if [tuple(r["case"]) for r in refs]!=CASES:
        raise ValueError("missing or mismatched reference states")
    with args.output.open("x",encoding="utf-8") as f:
        for ref in refs:
            print(json.dumps(evaluate(ref),allow_nan=False),file=f,flush=True)
