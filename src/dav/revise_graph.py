"""以最近一次更正为界，压缩公开历史。固定一组场景权重后做有限期反向递推。"""
from dataclasses import dataclass

from .revise_model import BUDGETS, MODELS, LIMIT, advance, mismatch, prior

CAP = .20
EVENTS = {"A": {"yes": "y", "change": "a"},
          "V": {"clear": "c", "unsure": "u", "change": "v"},
          "P": {"same": "s", "change": "p"}}
EQUAL = (1/3, 1/3, 1/3)
ZERO = (0., 0., 0.)


def dot(x, y):
    return x[0]*y[0]+x[1]*y[1]+x[2]*y[2]


def combine(rows):
    return tuple(sum(v) for v in zip(*rows)) if rows else ZERO


def reduce_key(key, action, event):
    before, after, _ = key
    c = "m" if event == "amend" else EVENTS[action][event]
    if event == "change":
        return "".join(sorted(before+after+c)), "", False
    return before, "".join(sorted(after+c)), event == "yes"


@dataclass(slots=True)
class State:
    key: tuple
    b: int
    good: tuple
    totals: tuple
    risk: tuple
    options: dict

    def safe(self, models, limit):
        return max(self.risk[i] for i in models) <= limit


class Graph:
    """无量化压缩。保存每个模型的联合概率而非随历史重置模型权重。"""
    def __init__(self, budget, band, moving=False, extra_guards=()):
        self.endpoints = MODELS + tuple(extra_guards)
        self.moving = moving
        self.budget, self.band = budget, band
        self.nodes, self.lookup = [], {}
        mass = tuple(prior(m, band) for m in self.endpoints)
        self.root = self._build(("", "", False), mass)
        self.strings = []
        for n in self.nodes:
            self.strings.append(1+sum(self.strings[c] for opts in n.options.values()
                                      for c in opts.values()))

    def _build(self, key, mass):
        if key in self.lookup:
            return self.lookup[key]
        pre, post, ticket = key
        b = self.budget-len(pre)-len(post)
        good = tuple(sum(u[:2]) for u in mass[:3])
        total = tuple(sum(u) for u in mass)
        if not all(total):
            raise ValueError("design endpoints must have common support")
        risk = tuple(mismatch(u) for u in mass)
        options = {}
        for a, events in EVENTS.items():
            if (a == "A" and (ticket or b < 3)) or (a != "A" and b < 4):
                continue
            children = {}
            replies = list(events)
            if self.moving and a == "A" and (pre+post).count("m") < 2:
                replies.append("amend")
            for event in replies:
                if event == "change" and (b < 4 or not any(risk)):
                    continue
                nxt = reduce_key(key, a, event)
                if nxt not in self.lookup:
                    # amend 也表明原案获得批准。新偏好不改变隐队列的后验。
                    evidence = "yes" if event == "amend" else event
                    rows = tuple(advance(u, m, a, evidence) for m, u in zip(self.endpoints, mass))
                    if not any(map(sum, rows)):
                        continue
                    self._build(nxt, rows)
                children[event] = self.lookup[nxt]
            options[a] = children
        self.lookup[key] = i = len(self.nodes)
        self.nodes.append(State(key, b, good, total[:3], risk, options))
        return i

    def best(self, weights=EQUAL, *, models=(0, 1, 2), cap=CAP, limit=LIMIT,
             actions="PVA", max_v=None, local=False, frozen=False, pause=True, rate=0.):
        """返回三个固定环境中的成功质量和完整可执行的响应树。"""
        if min(weights) < 0 or abs(sum(weights)-1) > 1e-9:
            raise ValueError("invalid weights")
        if not 0 <= rate <= 1 or (rate and not self.moving):
            raise ValueError("amendment rate")
        values, choices = [], []
        for state in self.nodes:
            pre, post, ticket = state.key
            if frozen and pre:
                values.append(ZERO)
                choices.append("S")
                continue
            selected = "S"
            best_row = ZERO
            high = 0.
            if ticket and state.b >= 2 and state.safe(models, limit):
                selected = "W"
                best_row = state.good
                high = self._value(state, best_row, weights, local)
            for a, children in state.options.items():
                if a not in actions or (ticket and not pause):
                    continue
                if a == "V" and max_v is not None:
                    count = sum((pre+post).count(c) for c in "cuv")
                    if count >= max_v:
                        continue
                if a == "A":
                    # 若无复核重批余量，获批后必须能立即执行。
                    bound = min(cap, limit) if state.b < 5 or not pause else cap
                    if not self.nodes[children["yes"]].safe(models, bound):
                        continue
                if "amend" in children:
                    yes, amend = values[children["yes"]], values[children["amend"]]
                    change = values[children["change"]] if "change" in children else ZERO
                    row = tuple((1-rate)*x+rate*y+z for x, y, z in zip(yes, amend, change))
                else:
                    row = combine([values[i] for i in children.values()])
                value = self._value(state, row, weights, local)
                if value > high:
                    high, selected, best_row = value, a, row
            values.append(best_row)
            choices.append(selected)

        def extract(i):
            a = choices[i]
            tree = {"a": a}
            if a in EVENTS:
                tree["next"] = {o: extract(j) for o, j in self.nodes[i].options[a].items()}
            return tree

        return values[self.root], extract(self.root)

    @staticmethod
    def _value(state, row, weights, local):
        if local:
            return min(x/z for x, z in zip(row, state.totals))
        return dot(row, weights)


def choose(tree, view, stamp):
    """提交前独立复核当前票据与上一步批准快照。"""
    if view["done"]:
        raise ValueError("terminal observation")
    if view["written"]:
        return "R"
    action = tree["a"]
    if action == "W":
        actual = (view["left"], view["version"], view["values"])
        return "W" if view["ticket"] and stamp == actual and view["left"] >= 2 else "S"
    if action == "A" and (view["ticket"] or view["left"] < 3):
        return "S"
    return action


def observe(tree, view, action, event):
    stamp = None
    if action == "A" and event == "yes":
        stamp = (view["left"]-1, view["version"], view["values"])
    return tree.get("next", {}).get(event, {"a": "S"}), stamp


def inspect():
    from .revise_eval import evaluate
    summary = {}
    for h in BUDGETS:
        for b in (0, 1):
            graph = Graph(h, b)
            arms = {}
            for label, opts in (("equal", {}), ("two", {"max_v": 2}),
                                ("ordinary", {"actions": "PA"}),
                                ("nominal", {"models": (0,), "weights": (1., 0., 0.)})):
                values, tree = graph.best(**opts)
                exact = [evaluate(tree, m, b, h) for m in MODELS]
                if max(abs(x-y["success"]) for x, y in zip(values, exact)) > 1e-10:
                    raise RuntimeError("independent evaluation differs")
                if label != "nominal" and any(
                        u["max_write"] > LIMIT+1e-12 or u["max_approval"] > CAP+1e-12
                        for u in exact):
                    raise RuntimeError("leaf not certified")
                arms[label] = dict(action=tree["a"], success=values,
                                   worst_write=max(u["max_write"] for u in exact),
                                   worst_approval=max(u["max_approval"] for u in exact))
            summary[f"{h}/{b}"] = dict(nodes=len(graph.nodes), histories=graph.strings[-1],
                                       arms=arms)
    return summary


if __name__ == "__main__":
    import json
    print(json.dumps(inspect(), sort_keys=True, separators=(",", ":")))
