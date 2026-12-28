"""固定分配。历史封存、历史开发和冒烟客户都禁止回流新组。"""
from pathlib import Path
import json
from .intent_single import study as before
from .intent_sample import fresh
from .suffix_sample import assign, PANEL_SEED

BALANCED = ("modify", "return", "exchange", "cancel") * 3
LIGHT = ("modify", "return", "exchange", "cancel", "exchange", "return") * 2
SCARCE = ("modify", "exchange", "exchange", "return", "cancel", "return",
          "exchange", "cancel", "exchange", "return", "exchange", "cancel")


def unused(root):
    used = {r["group"] for name in ("ic31", "ic33") for p in before(root, name).values() for r in p}
    return {k: {u: values for u,values in by.items() if u not in used}
            for k,by in fresh(root).items() if k != "multi"}


def allocate(pool):
    for n in (2,1):
        for slots in (BALANCED, LIGHT, SCARCE):
            try:
                rows = assign(pool, slots*n + ("exchange",))
            except ValueError:
                continue
            if len({t["group"] for t in rows}) != len(rows):
                raise ValueError("overlap")
            return dict(dev=rows[:12], replication=rows[12:-1], smoke=rows[-1:]), slots
    raise ValueError("insufficient fresh customers")


def study(root, name):
    if name not in ("mc34","mc35","mc36"):
        raise ValueError(name)
    p, _ = allocate(unused(root))
    if name == "mc36":
        if len(p["replication"]) != 12:
            raise ValueError("no complete replication cohort")
        return dict(dev=p["replication"], smoke=p["smoke"])
    return dict(dev=p["dev"], smoke=p["smoke"])


if __name__ == "__main__":
    pool = unused(Path("results/external_tau_59a200c"))
    p, slots = allocate(pool)
    print(json.dumps(dict(remaining=len(set().union(*pool.values())), seed=PANEL_SEED,
                          counts={k:len(v) for k,v in pool.items()}, slots=slots,
                          panels={k:len(v) for k,v in p.items()})))
