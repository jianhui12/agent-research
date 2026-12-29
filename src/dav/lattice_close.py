"""closure49 双件修改和换货。在五批历史合成账户之外复现 lattice47 设计。"""
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

from . import lattice_field as field, lattice_panel as panel


PANEL_SEED = 11491
N = 192
SPLIT = "closure49"
KINDS = panel.choice_panel.GOODS
ARMS = "plain v47 v48 direct49 freeze49 clone_v49 v49".split()
FROZEN = dict(
    field.FROZEN,
    field48_sha256="a1ea8f7b612014d5e03a8f4fade8c0c8dcab5edda0de526c5ac281ef00119930",
    field48_database_sha256="9884f7fc0fb5f852ace0db8a6ee73df403a04479a6c515f8b7268c2c201a7f5b",
)


def _design():
    return panel._design(kinds=KINDS, sample_seed=PANEL_SEED)


def _history(source, main, references):
    excluded, used, hashes = field._history(source, main, references)
    data, inventory = field._generate(source, excluded, used)
    return panel._append_history(source, excluded, used, hashes, data, inventory,
                                 field.SPLIT, field.PANEL_SEED)


def _check_frozen(hashes):
    field._check_frozen({key: hashes.get(key) for key in field.FROZEN})
    if hashes != FROZEN or any(len(v) != 64 for v in hashes.values()):
        raise ValueError("field48 frozen definitions changed or missing")


def _generate(source, excluded, used):
    return panel._generate(source, excluded, used, sample_seed=PANEL_SEED,
                           offset=panel.OFFSET + panel.N + field.N, kinds=KINDS,
                           basket_fn=panel.extra._basket)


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
