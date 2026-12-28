"""抽样时排除既往用户，包括旧版 24 名封存客户。"""
from pathlib import Path
from .suffix_sample import inventory, splits as prior, assign, STRATA, PANEL_SEED


def fresh(root):
    used = {t["group"] for panel in prior(root).values() for t in panel}
    return {k: {u: v for u, v in by.items() if u not in used}
            for k, by in inventory(root).items()}


def panels(choices):
    try:
        rows = assign(choices, STRATA * 4 + ("return",))
    except ValueError:
        rows = assign(choices, STRATA * 2 + ("return",))
    return dict(dev=rows[:12], replicate=rows[12:-1], smoke=rows[-1:])


def splits(root):
    return panels(fresh(root))


if __name__ == "__main__":
    inv = fresh(Path("results/external_tau_59a200c"))
    print({k: len(v) for k, v in inv.items()}, "unique", len(set().union(*inv.values())))
    print({k: len(v) for k, v in panels(inv).items()})
