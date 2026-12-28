"""按用户而非题号排除历次面板。仅用于抽样和离线核验。"""
from collections import defaultdict
import json
from pathlib import Path

from .op_sample import group, old_splits, splits as op, load, WRITES, seed, writes
from .tx_sample import splits as tx

PANEL_SEED = 11307
STRATA = ("multi", "multi", "modify", "return", "exchange", "cancel")


def inventory(root):
    used = {t["group"] for f in (old_splits, op, tx)
            for rows in f(root).values() for t in rows}
    cat = load(root)
    used.update(group(t.user_id) for k in ("retail/dev", "retail/test") for t in cat[k])
    historical = json.loads((root/"historical_trajectories/gpt-4o-retail.json").read_text())
    used.update(group(r["info"]["task"]["user_id"]) for r in historical if writes(r["traj"]))
    choices = defaultdict(lambda: defaultdict(list))
    for i, t in enumerate(cat["retail/train"]):
        u = group(t.user_id)
        ops = [a.name.split("_")[0] for a in t.actions if a.name in WRITES]
        if u not in used and ops:
            k = "multi" if len(ops) > 1 else ops[0]
            choices[k][u].append(i)
    return choices


def assign(choices, slots):
    # 增广路径分配，避免跨层用户过早占用稀少层。
    taken = {}
    def place(j, seen):
        k = slots[j]
        for u in sorted(choices.get(k, {}), key=lambda x: (seed(PANEL_SEED, j, x), x)):
            if u in seen:
                continue
            seen.add(u)
            if u not in taken or place(taken[u], seen):
                taken[u] = j
                return True
        return False
    for j in range(len(slots)):
        if not place(j, set()):
            raise ValueError("没有满足分层与用户隔离条件的分配")
    panel = [None] * len(slots)
    for u, j in taken.items():
        i = min(choices[slots[j]][u], key=lambda x: seed(PANEL_SEED, "task", x))
        panel[j] = dict(domain="retail", split="train", index=i, group=u, id=f"retail/train/{i}")
    return panel


def splits(root):
    panel = assign(inventory(root), STRATA * 6 + ("multi",))
    return dict(dev=panel[:12], hold=panel[12:36], smoke=panel[36:])


if __name__ == "__main__":
    root = Path("results/external_tau_59a200c")
    inv = inventory(root)
    print("inventory", {k: len(v) for k, v in inv.items()},
          "users", len(set().union(*inv.values())))
    print("split", {k: len(s) for k, s in splits(root).items()})
