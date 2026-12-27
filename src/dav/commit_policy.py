"""Frozen controls and a per-episode request meter."""
from collections import Counter
from importlib import import_module

from .commit_bank import LEAVES


class View:
    def __init__(self, record):
        self.old = tuple(record["panel"][k]["old"] for k in LEAVES)
        self.topology = record["topology"]
        self._calls = [record["panel"][k]["requests"] for k in LEAVES]
        self.trace = []
        self.info = []

    def ask(self, i, route):
        if (i,route) not in self.trace:
            self.trace.append((i,route))
        return self._calls[i][route]["value"]

    def read(self, i, routes):
        return tuple(self.ask(i,k) for k in routes)

    def cost(self):
        return [self._calls[i][k] for i,k in self.trace]


def propose(name, view, train):
    if name.startswith("v") and name[1:].isdigit():
        return import_module(".cc"+name[1:],__package__).select(view,train)
    out = []
    for i,old in enumerate(view.old):
        if name == "always_a":
            value = view.ask(i,"a")
        elif name == "vote":
            # Three new votes, never replace by an invalid value or a plurality tie.
            v,n = Counter(view.read(i,"abr")).most_common(1)[0]
            value = v if n>=2 else old
        else:
            raise ValueError(name)
        out.append(value if value is not None else old)
    return out


def training(rows):
    # Leave out entire tasks before passing calibration observations to a rule.
    return [(r["case"], [(i, r["panel"][k]["old"],
             {z:v["value"] for z,v in r["panel"][k]["requests"].items()}, r["answers"][i])
             for i,k in enumerate(LEAVES)]) for r in rows]
