"""与三批过往交互互斥的最后一批账户。"""
from copy import deepcopy
import json
from pathlib import Path
from . import pre_next, pre_revision, pre_panel
from .op_sample import group
from .suffix_sample import PANEL_SEED

ARMS="plain v42 clone_v43 v43".split()


def tasks(root):
    return deepcopy(pre_next._panel(Path(root).resolve(),11431)[0])


def summary(root):
    return deepcopy(pre_next._panel(Path(root).resolve(),11431)[1])


def study(root,name):
    if name!="pre43" or Path(root).resolve()!=Path("results/external_tau_59a200c").resolve():
        raise ValueError("unknown final panel")
    smoke=pre_next.primary(root,"pre41")["smoke"]
    dev=[dict(domain="retail",split=name,index=i,id=f"retail/{name}/{i}",group=group(t.user_id))
         for i,t in enumerate(tasks(root))]
    past=[group(t.user_id) for m in (pre_panel,pre_revision,pre_next) for t in m.tasks(root)]
    if len(set(past+[x["group"] for x in smoke+dev]))!=69:
        raise ValueError("overlapping users")
    return dict(smoke=smoke,dev=dev)


if __name__=="__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")),sort_keys=True))
