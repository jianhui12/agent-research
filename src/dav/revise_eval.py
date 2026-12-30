"""从各初始隐状态逐支展开已给定的策略树。独立于求解器及随机交互循环。"""
from math import isclose, isfinite

from .revise_model import kernel, prior


_EVENTS = {"P": ("same", "change"), "V": ("clear", "unsure", "change"),
           "A": ("yes", "change")}
_COST = {"P": "probes", "V": "checks", "A": "offers"}
_STOP = {"a": "S"}


def _validate(node, left, ticket=False):
    """包括显式列出但在当前模型中没有概率质量的分支。"""
    if not isinstance(node, dict) or "a" not in node or set(node) - {"a", "next"}:
        raise ValueError("bad tree node")
    a = node["a"]
    if a in ("W", "S"):
        if node.get("next", {}) != {}:
            raise ValueError("terminal actions cannot have children")
        if a == "W" and (not ticket or left < 2):
            raise ValueError("write requires adjacent yes and two steps")
        return
    if left <= 0 or not isinstance(a, str) or a not in _EVENTS:
        raise ValueError("invalid action or exhausted budget")
    if a == "A" and ticket:
        raise ValueError("consecutive approval with an active ticket")
    branches = node.get("next")
    if not isinstance(branches, dict) or not set(branches) <= set(_EVENTS[a]):
        raise ValueError("invalid response branch")
    for event, child in branches.items():
        _validate(child, left-1, event == "yes")


def _record(book, prefix, mass, incorrect):
    row = book.setdefault(prefix, [0., 0.])
    row[0] += mass
    if incorrect:
        row[1] += mass


def _maximum(book):
    return max((wrong/total for total, wrong in book.values() if total > 0), default=0.)


def evaluate(tree, model, band, budget):
    """按公开响应前缀合计各类客户的到达质量，最后再求条件风险的最大值。"""
    if type(budget) is not int or budget < 1 or type(band) is not int or band not in (0, 1):
        raise ValueError("invalid group")
    _validate(tree, budget)
    entry = prior(model, band)
    if (len(entry) != 8 or any(not isfinite(x) or x < 0 for x in entry)
            or not isclose(sum(entry), 1., abs_tol=1e-12, rel_tol=1e-12)):
        raise ValueError("invalid prior")
    votes, writes, transitions = {}, {}, {}
    out = dict(success=0., wrong=0., writes=0., early=0., repeat_ok=0.,
               after_yes=0., yes_revised=0., quit=0., stop=0., steps=0.,
               checks=0., probes=0., offers=0., approvals=0., changes=0.)

    def visit(node, left, path, mass, initial, k, mute, seen_yes, revised):
        a = node["a"]
        if a == "S":
            out["stop"] += mass
            out["steps"] += mass * int(left > 0)
            return
        if a == "W":
            _record(writes, path, mass, k > 0)
            out["steps"] += 2*mass
            out["writes"] += mass
            if k:
                out["wrong"] += mass
            else:
                out["success"] += mass
                out["repeat_ok"] += mass * int(initial >= 2)
                out["after_yes"] += mass * int(revised)
            return

        out[_COST[a]] += mass
        out["steps"] += mass
        key = (a, k, mute)
        if key not in transitions:
            p = kernel(model, a, k, mute)
            if (any(not isfinite(x) or x < 0 for x in p.values())
                    or not isclose(sum(p.values()), 1., abs_tol=1e-12, rel_tol=1e-12)):
                raise ValueError("invalid response mass")
            transitions[key] = [(e, x) for e, x in p.items() if x > 0]
        for e, prob in transitions[key]:
            weight = mass * prob
            if not weight:
                continue
            if e == "quit":
                out["quit"] += weight
                continue
            if e not in _EVENTS[a] or (e == "change" and not k):
                raise ValueError("impossible response")
            branch = path + (e,)
            if e == "yes":
                _record(votes, branch, weight, k > 0)
                out["approvals"] += weight
                # 更正只能减少剩余数。当前 k>0 时若已有旧批准，则此前已计入。
                if k and not seen_yes:
                    out["early"] += weight
            if e == "change":
                out["changes"] += weight
                if seen_yes and not revised:
                    out["yes_revised"] += weight
            visit(node["next"].get(e, _STOP), left-1, branch, weight, initial,
                  k-int(e == "change"), mute, seen_yes or e == "yes",
                  revised or (seen_yes and e == "change"))

    for state, mass in enumerate(entry):
        if mass > 0:
            initial, mute = divmod(state, 2)
            visit(tree, budget, (), mass, initial, initial, mute, False, False)
    if not isclose(out["stop"] + out["quit"] + out["writes"], 1., abs_tol=1e-10):
        raise ArithmeticError("terminal mass mismatch")
    out.update(max_write=_maximum(writes), max_approval=_maximum(votes),
               leaves=len(writes), approval_prefixes=len(votes))
    return out
