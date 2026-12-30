"""小预算精确基准。只从待测模块取词集，概率、逐路径判分和闭式求和独立给出。"""

from collections import defaultdict
from fractions import Fraction as F
from typing import NamedTuple

import pytest

from dav.commit_plan import words


LIMIT = F(1, 5)


class Result(NamedTuple):
    success: F
    wrong: F
    max_risk: F

    @property
    def utility(self):
        return self.success - 4 * self.wrong


def _plans(left, ticket=False):
    """只列继续分支的原子动作。改口、离开及执行分支由下方响应树展开。"""
    if ticket:
        # 获批即停被策略类排除。审批可能引发改口，不能据此宣称它被停止弱支配。
        yield ("write", "receipt")
    else:
        yield ("stop",)
        if left >= 3:
            for following in _plans(left - 1, ticket=True):
                yield ("offer",) + following
    if left >= 4:
        for following in _plans(left - 1, ticket=False):
            yield ("probe",) + following


# 各行依次为离开、改口、沿原方案继续的无条件概率。每轮给定状态独立。
# P 留存 3/4、A 留存 4/5。仍有隐藏修订且留下时，分别以 1/2、1/4 改口。
RESPONSES = {
    ("probe", False): (F(1, 4), F(0), F(3, 4)),
    ("probe", True): (F(1, 4), F(3, 8), F(3, 8)),
    ("offer", False): (F(1, 5), F(0), F(4, 5)),
    ("offer", True): (F(1, 5), F(1, 5), F(3, 5)),
}


def _paths(left, plan, hidden, split, stop_high):
    """返回可观察的响应前缀、终局标签与条件概率。标签不参与策略选择。"""
    action, rest = plan[0], plan[1:]
    assert left > 0
    if action == "stop":
        yield ("stop",), "miss", F(1)
        return
    if action == "write":
        assert rest == ("receipt",) and left >= 2
        yield (), "wrong" if hidden else "success", F(1)
        return

    quit_p, change_p, ordinary_p = RESPONSES[action, hidden]
    yield ("quit",), "miss", quit_p
    if change_p:
        recovery = ("offer", "write", "receipt") if left - 1 >= 3 else ("stop",)
        for history, outcome, p in _paths(left - 1, recovery, False, split, stop_high):
            yield ("changed",) + history, outcome, change_p * p

    if action == "offer":
        replies = [("approved", F(1), rest)]
    elif split:
        low = F(1, 10) if hidden else F(9, 10)
        replies = [("L", low, rest), ("H", 1 - low, ("stop",) if stop_high else rest)]
    else:
        replies = [("same", F(1), rest)]
    for reply, weight, tail in replies:
        for history, outcome, p in _paths(left - 1, tail, hidden, split, stop_high):
            yield (reply,) + history, outcome, ordinary_p * weight * p


def _tree(b, plan, *, split=False, stop_high=False):
    """按每个实际执行前缀合并两种隐状态，取最大条件错写概率。"""
    total = defaultdict(F)
    writes = defaultdict(F)
    wrong = defaultdict(F)
    for hidden in (False, True):
        for history, outcome, probability in _paths(b, plan, hidden, split, stop_high):
            mass = F(1, 2) * probability
            total[outcome] += mass
            if outcome != "miss":
                assert history[-1] == "approved"
                writes[history] += mass
                if outcome == "wrong":
                    wrong[history] += mass
    assert sum(total.values()) == 1
    risk = max((wrong[h] / n for h, n in writes.items()), default=F(0))
    return Result(total["success"], total["wrong"], risk)


def _formula(b, word):
    """按首次改口位置分解成功概率，另加全程未改口且最终执行的两类质量。"""
    def undisclosed(prefix):
        return F(1, 2) * F(3, 8) ** prefix.count("P") * F(3, 5) ** prefix.count("A")

    recovered = sum((
        undisclosed(word[:j]) * (F(3, 8) if ch == "P" else F(1, 5)) * F(4, 5)
        for j, ch in enumerate(word) if b - j >= 4
    ), F(0))
    if not word.endswith("A"):
        return Result(recovered, F(0), F(0))
    clean = F(1, 2) * F(3, 4) ** word.count("P") * F(4, 5) ** word.count("A")
    bad = undisclosed(word)
    return Result(recovered + clean, bad, bad / (clean + bad))


def _encode(plan):
    return "".join({"probe": "P", "offer": "A"}.get(action, "") for action in plan)


@pytest.mark.parametrize("b,count", [(3, 2), (4, 4), (5, 8), (6, 14), (7, 24), (8, 40)])
def test_words_match_exhaustive_decision_trees(b, count):
    plans = list(_plans(b))
    tree = {_encode(plan): _tree(b, plan) for plan in plans}
    generated = list(words(b))
    assert len(plans) == len(tree) == len(generated) == count
    assert set(generated) == set(tree)
    exact = {w: _formula(b, w) for w in generated}
    assert tree == exact
    feasible = {w for w, result in tree.items() if result.max_risk <= LIMIT}
    assert feasible == {w for w, result in exact.items() if result.max_risk <= LIMIT}
    for field in ("success", "utility"):
        optimum = max(getattr(tree[w], field) for w in feasible)
        assert optimum == max(getattr(exact[w], field) for w in feasible)


def test_two_distinct_continuing_replies_make_fixed_words_strictly_worse():
    # 唯一变化是未改口的 P 现在返回 L 或 H。盲词仍按细分后的每个执行前缀判风险。
    plans = {_encode(p): p for p in _plans(4)}
    assert set(plans) == set(words(4)) == {"", "P", "A", "PA"}
    blind = {w: _tree(4, p, split=True) for w, p in plans.items()}
    feasible = {w: r for w, r in blind.items() if r.max_risk <= LIMIT}
    assert set(feasible) == {"", "P"}
    best = max(r.utility for r in feasible.values())
    assert best == max(r.success for r in feasible.values()) == F(3, 20)
    # 同一个 P 后，L 才审批，H 停止。改口分支仍统一重签。
    adaptive = _tree(4, plans["PA"], split=True, stop_high=True)
    assert adaptive == Result(F(21, 50), F(9, 800), F(1, 25))
    assert adaptive.max_risk <= LIMIT and adaptive.success > best
    assert adaptive.utility == F(3, 8) > best
