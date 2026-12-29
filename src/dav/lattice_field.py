"""field48 四操作独立合成面板。历史定义只用于排除重复。"""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from . import lattice_panel as panel
from .tau_tasks import seed


PANEL_SEED = 11481
N = 192
SPLIT = "field48"
KINDS = panel.extra.KINDS
ARMS = "plain v46 v47 all48 freeze48 clone_v48 v48".split()
FROZEN = dict(
    panel.FROZEN,
    lattice47_sha256="869a1a45124fd09199b107501562548d3abda24f08d8c85913c51927b16adce7",
    lattice47_database_sha256="57e9a8de556700d31942a25abcf0c024b06710ec7c0d569c3c8d001ff77cddd5",
)


def _design():
    return panel._design(kinds=KINDS, sample_seed=PANEL_SEED)


def _history(source, main, references):
    excluded, used, hashes = panel._history(source, main, references)
    data, inventory = panel._generate(source, excluded, used)
    return panel._append_history(source, excluded, used, hashes, data, inventory,
                                 panel.SPLIT, panel.PANEL_SEED)


def _check_frozen(hashes):
    panel._check_frozen({key: hashes.get(key) for key in panel.FROZEN})
    if hashes != FROZEN or any(len(v) != 64 for v in hashes.values()):
        raise ValueError("lattice47 frozen definitions changed or missing")


def _basket(products, catalog, pivots, uid, user, row, index, attempt, *, sample_seed, offset):
    order, option = panel.extra._basket(products, catalog, pivots, uid, user, row, index, attempt,
                                        sample_seed=sample_seed, offset=offset)
    if row["kind"] != "ret":
        return order, option
    # 退货改口始终为三件中的两件。隐藏目标与备选共享一件。
    if len(order["items"]) != 3:
        return None
    target = option[0]
    pivot = seed(sample_seed, "return", index) % 2
    removed = target["item_ids"][pivot]
    spare = dict(target, item_ids=[i["item_id"] for i in order["items"] if i["item_id"] != removed])
    return order, (target, spare, pivot, "items")


def _generate(source, excluded, used):
    return panel._generate(source, excluded, used, sample_seed=PANEL_SEED,
                           offset=panel.OFFSET + panel.N, kinds=KINDS, basket_fn=_basket)


@lru_cache(maxsize=2)
def _panel(root):
    return panel._build(root, PANEL_SEED, _history, _check_frozen, _generate)


def initial(root):
    return deepcopy(_panel(Path(root).resolve())[0])


def tasks(root):
    return deepcopy(_panel(Path(root).resolve())[1])


def labels(root):
    return deepcopy(_panel(Path(root).resolve())[2])


def summary(root):
    return deepcopy(_panel(Path(root).resolve())[3])


def database(root):
    return deepcopy(_panel(Path(root).resolve())[4])


def rows(root):
    return panel._rows(tasks(root), SPLIT)


def study(root, name):
    return panel._study(root, name, SPLIT, rows)


if __name__ == "__main__":
    print(json.dumps(summary(panel.ROOT), sort_keys=True))
