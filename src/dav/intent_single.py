"""v33 单笔新用户。原双批及早期封存用户只参与排除。"""
from pathlib import Path
from .intent_sample import fresh, splits
from .suffix_sample import assign, PANEL_SEED


def single(choices, old):
    used = {t["group"] for panel in old.values() for t in panel}
    pool = {k: {u: v for u,v in by.items() if u not in used} for k,by in choices.items()}
    rows = assign(pool, ("modify","return","exchange","cancel")*3 + ("exchange",))
    if len({r["group"] for r in rows} - used) != 13:
        raise ValueError("single cohort overlap")
    return dict(dev=rows[:12], smoke=rows[12:])


def study(root, run):
    if run not in ("ic31","ic32","ic33"):
        raise ValueError(run)
    old = splits(root)
    return single(fresh(root), old) if run == "ic33" else old


if __name__ == "__main__":
    p = study(Path("results/external_tau_59a200c"), "ic33")
    print(PANEL_SEED, {k:len(v) for k,v in p.items()})
