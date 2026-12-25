"""Replay the 32 saved V1R2 states without solving the oracle again."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from compare_sources import CASES, build, key
from dav.adaptive_paths import PathPlanner


def evaluate(ref):
    s,c = build(ref["case"])
    q = ref["oracle"]
    result = {"case":ref["case"]}
    for mode in ("commit","blind","adaptive"):
        p = PathPlanner(c,mode=mode)
        start = perf_counter()
        d = p.decide(s)
        elapsed = perf_counter()-start
        e = getattr(d,"paths",None)
        row = dict(action=key(d),regret=q[key(d)]-ref["optimum"],
                   seconds=elapsed,replays=d.recovery_replays,paths=e)
        if e:
            row["v_gap"] = e["q_verify"]-q["verify/"+e["verify"]]
            row["r_gap"] = e["q_recover"]-q["recover/"+e["source"]]
            if min(row["v_gap"],row["r_gap"]) < -1e-8:
                raise AssertionError("restricted action beats exact oracle")
            if mode=="adaptive" and (abs(e["q_verify"]-result["blind"]["paths"]["q_verify"])>1e-8
                    or e["q_recover"]>result["blind"]["paths"]["q_recover"]+1e-8):
                raise AssertionError("non-nested rollback action set")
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
