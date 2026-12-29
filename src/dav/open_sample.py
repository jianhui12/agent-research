"""Fresh single-write customers outside all earlier panels. No identifiers printed."""
from pathlib import Path
from collections import Counter
import json

from .conflict_sample import unused, allocate
from .suffix_sample import PANEL_SEED, seed


def reserve(pool, previous):
    exclude = {r["group"] for panel in previous.values() for r in panel}
    remaining = set().union(*pool.values()) - exclude
    users = sorted(remaining, key=lambda u: (seed(PANEL_SEED,"oi37",u),u))
    if len(users) < 2:
        raise ValueError("no independent smoke user")
    rows = []
    for u in users[:11]:
        choices = [i for by in pool.values() for i in by.get(u,[])]
        i = min(choices, key=lambda v:(seed(PANEL_SEED,"open-task",v),v))
        rows.append(dict(domain="retail", split="train", index=i, group=u, id=f"retail/train/{i}"))
    assert len({r["group"] for r in rows}-exclude)==len(rows)
    return dict(dev=rows[:-1],smoke=rows[-1:])


def study(root,name):
    if name not in ("oi37","oi38","oi39"):
        raise ValueError(name)
    pool = unused(root)
    previous,_ = allocate(pool)
    p = reserve(pool,previous)
    if name=="oi39":
        # No automatic execution. Only the prespecified independent comparison.
        if len(previous["replication"]) != 12:
            raise ValueError("no independent cohort")
        return dict(dev=previous["replication"], smoke=p["smoke"])
    return p


if __name__=="__main__":
    root = Path("results/external_tau_59a200c")
    pool = unused(root)
    previous,_ = allocate(pool)
    p = reserve(pool,previous)
    tag = {i:k for k,by in pool.items() for values in by.values() for i in values}
    print(json.dumps(dict(seed=PANEL_SEED, development=len(p["dev"]), smoke=len(p["smoke"]),
                          excluded=sum(map(len,previous.values())),
                          strata=Counter(tag[t["index"]] for t in p["dev"]))))
