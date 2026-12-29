"""分开报告历史重叠的训练迁移组和未参加 DAV 交互的开发集复验组。"""
from collections import Counter, defaultdict
import json
from pathlib import Path

from .op_sample import group, old_splits, splits as op, load, WRITES, writes
from .tx_sample import splits as tx
from .suffix_sample import splits as sf, seed, PANEL_SEED
from .intent_single import study as ic
from .open_sample import study as oi
from .conflict_sample import study as mc

NAMES = {"lk39":"train","lk39r":"dev","lk39r2":"dev"}
ARMS = "plain v35 v38 form39 full39 brief39 now39 freeze39 clone_v39 fresh_1_v39 fresh_2_v39 v39".split()


def allocate(by, previous, dev_users, history):
    """同一用户只占一个位置。同操作层优先覆盖多件，其次按种子排序。"""
    def rank(t):
        return (not t["several"], seed(PANEL_SEED,"link39",t["id"]), t["id"])
    def clean(t):
        return {k:v for k,v in t.items() if k not in ("several","kind")}
    independent = []
    chosen = set(previous)
    for t in sorted(by["dev"], key=rank):
        u = t["group"]
        if u not in chosen and u not in history:
            independent.append(clean(t))
            chosen.add(u)
    chosen.update(dev_users)
    train = sorted(by["train"], key=rank)
    transfer = []
    for op in ("modify","return","exchange","cancel")*3:
        item = next((t for t in train if t["kind"]==op and t["group"] not in chosen),None)
        if item is None:
            raise ValueError("insufficient transfer inventory")
        chosen.add(item["group"])
        transfer.append(clean(item))
    smoke = next(t for t in train if t["group"] not in chosen)
    if not independent or len(independent)!=len({t["group"] for t in independent}):
        raise ValueError("missing independent development split")
    order = lambda t: seed(PANEL_SEED,"link39_order",t["id"])
    return dict(train=sorted(transfer,key=order),dev=sorted(independent,key=order),smoke=[clean(smoke)])


def inventory(root,include_pool=False):
    previous = {t["group"] for p in [
        old_splits(root),op(root),tx(root),sf(root),ic(root,"ic31"),ic(root,"ic33"),
        mc(root,"mc34"),mc(root,"mc36"),oi(root,"oi37")] for rows in p.values() for t in rows}
    hist = json.loads((root/"historical_trajectories/gpt-4o-retail.json").read_text())
    history = {group(r["info"]["task"]["user_id"]) for r in hist if writes(r["traj"])}
    catalog = load(root)
    dev = {group(t.user_id) for t in catalog["retail/dev"]}
    test = {group(t.user_id) for t in catalog["retail/test"]}
    by = defaultdict(list)
    for split in ("train","dev"):
        for i,t in enumerate(catalog["retail/"+split]):
            refs = [a for a in t.actions if a.name in WRITES]
            if len(refs)!=1:
                continue
            a, = refs
            by[split].append(dict(domain="retail", split=split, index=i, id=f"retail/{split}/{i}",
                                 group=group(t.user_id),kind=a.name.split("_")[0],
                                 several=len(a.kwargs.get("item_ids",[]))>1))
    p = allocate(by,previous,dev,history)
    all_rows = [r for rows in p.values() for r in rows]
    assert len({r["group"] for r in all_rows} - previous)==len(all_rows)
    tags = {r["id"]:r for rows in by.values() for r in rows}
    info = {}
    for k,rows in p.items():
        info[k] = dict(n=len(rows),historical=sum(r["group"] in history for r in rows),
                       test_user=sum(r["group"] in test for r in rows),
                       several=sum(tags[r["id"]]["several"] for r in rows),
                       kinds=Counter(tags[r["id"]]["kind"] for r in rows))
    info=dict(panels=info,excluded=len(previous),seed=PANEL_SEED)
    if include_pool:
        return p,info,by["train"],previous|dev
    return p,info


def study(root,name):
    if name not in NAMES:
        raise ValueError(name)
    panels,_ = inventory(root)
    return dict(dev=panels[NAMES[name]],smoke=panels["smoke"])


if __name__=="__main__":
    print(json.dumps(inventory(Path("results/external_tau_59a200c"))[1]))
