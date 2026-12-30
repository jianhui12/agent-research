"""有限预算下把未修订路径编译成动作词。决策器不导入模拟器。"""
from functools import lru_cache

from .commit_risk import complete


@lru_cache(None)
def words(b):
    """P 为复核，A 为披露。末尾 A 获批即提交，其余 A 获批后必须复核。"""
    if b < 3:
        return ("",)
    out = ["", "A"]
    if b >= 4:
        out.extend("P" + w for w in words(b-1))
    if b >= 5:
        out.extend("AP" + w for w in words(b-2))
    return tuple(out)


class Policy:
    def __init__(self, budget, table, renew=True, fused=()):
        self.budget = budget
        self.table = table
        self.renew = renew
        self.fused = fused
        self.last_cell = None
        self.cell = self.suffix = self.ticket = None

    def choose(self, v):
        """仅消费公开快照。返回动作后必须经 observe 登记回执。"""
        b = v["left"]
        if v["done"] or b <= 0:
            raise ValueError("terminal observation")
        if v["written"]:
            return "receipt"
        if not complete(v["values"]):
            if self.cell is None and b == 4:
                self.last_cell = (self.budget, 3, v["risk"])
                if self.last_cell in self.fused:
                    return "probe"
            return "fill" if self.cell is None and b >= 4 else "stop"
        if self.cell is None:
            if b < 3:
                return "stop"
            self.cell = (self.budget, b, v["risk"])
            self.suffix = self.table.get(self.cell, "")
            if self.suffix not in words(b):
                raise ValueError("infeasible program")
        valid = v["ticket"] and self.ticket == (b, v["version"], v["values"])
        if v["ticket"] and not valid:
            return "stop"
        if v["version"] > 0:
            if not self.renew:
                return "stop"
            if valid:
                return "write" if b >= 2 else "stop"
            return "offer" if b >= 3 else "stop"
        if not self.suffix:
            return "write" if valid and b >= 2 else "stop"
        op, self.suffix = self.suffix[0], self.suffix[1:]
        if op == "P":
            return "probe" if b >= 4 else "stop"
        return "offer" if b >= 3 and not valid else "stop"

    def observe(self, before, action, response):
        self.ticket = None
        if action == "offer" and response == "approved":
            self.ticket = (before["left"]-1, before["version"], before["values"])


def estimate(row):
    """在未修订且执行的路径上预测条件错误率。无数据时保守回退。"""
    return (row["wrong"]+.5)/(row["direct"]+1) if row["direct"] else 1.


def best(rows, feasible=lambda w: True, loss=0):
    """在可行词中精确最大化开发样本的完成数减错单罚分。"""
    def key(w):
        r = rows[w]
        return (loss*r["wrong"]-r["success"], r["wrong"], r["early"],
                r["steps"], len(w), w)
    return min((w for w in rows if feasible(w)), key=key)


def base_plans(cell, rows):
    _, b, _ = cell
    direct = "A"
    # 若无复核预算，固定复核基线回退至立即提案。
    once = "PA" if b >= 4 else direct
    gate = direct
    if estimate(rows[direct]) >= .20:
        gate = once if b >= 4 and estimate(rows[once]) < .20 else ""
    return dict(now=direct, once=once, v50=gate, v51=best(rows, loss=4))
