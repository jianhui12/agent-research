"""v88 在接管历史相同的条件下复验。"""
import json
from .renew_run import run
from .renew_stats import contrast

ARMS = ("linear", "split", "rebuild", "frozen")
SCENES = ("handoff", "partial")


def verify_prefix(data):
    j = data["fields"].index("signature")
    matches = 0
    for s in SCENES:
        for idx in range(len(data["seeds"][s])):
            ids = {data["paired"][s+"/"+arm][idx][j] for arm in ARMS}
            if len(ids) != 1 or 0 in ids:
                raise AssertionError((s, idx, "prehistory mismatch"))
            matches += 1
    return matches


if __name__ == "__main__":
    d = run(SCENES, ARMS, 388100, 32)
    d["matched"] = verify_prefix(d)
    d["ci"] = {}
    for key, scenes in (("all", SCENES), ("handoff", SCENES[:1]), ("partial", SCENES[1:])):
        for a, b in (("linear", "rebuild"), ("linear", "frozen"), ("split", "linear"),
                     ("split", "rebuild")):
            d["ci"][key+"/"+a+"/"+b] = contrast(d, scenes, a, b)
    print(json.dumps(d, sort_keys=True, separators=(",", ":")))
