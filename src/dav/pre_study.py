"""冻结任务和算法。正式面板与冒烟客户互斥。"""
from pathlib import Path
from .pre_panel import rows, summary
from .link_follow import study as old
from .suffix_sample import PANEL_SEED

ARMS = "plain v40 joint41 confirm41 freeze41 clone_v41 v41".split()
PANEL = "51f6ce006b9dd0609c8d5544d3f2495c110d3b809e2fbd8bc0034945c4581480"


def study(root, name):
    if (Path(root).resolve()!=Path("results/external_tau_59a200c").resolve() or
            name!="pre41" or summary(root)["sha256"]!=PANEL):
        raise ValueError("panel mismatch")
    smoke = old(root, "lk40")["smoke"]
    dev = rows(root)
    if len({r["group"] for r in smoke+dev})!=25:
        raise ValueError("overlap")
    return dict(smoke=smoke, dev=dev)


REV_ARMS = "plain v40 freeze41 clone_v41 v41".split()


def revision(root, name):
    from . import pre_revision
    if name!="rev41":
        raise ValueError(name)
    primary=study(root,"pre41")
    dev=pre_revision.rows(root)
    if len(dev)!=12 or len({r["group"] for r in primary["smoke"]+primary["dev"]+dev})!=37:
        raise ValueError("revision overlap")
    return dict(smoke=primary["smoke"],dev=dev)
