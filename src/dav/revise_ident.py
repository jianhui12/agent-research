"""沉默修订的二点模型。只计算理论分数，不载入交互实验的数据。"""
from fractions import Fraction as F
from math import comb
import json


def _inputs(k, upper, limit, accuracy):
    if type(k) is not int or k < 0:
        raise ValueError("核实次数必须是非负整数")
    u, e, a = (F(x) for x in (upper, limit, accuracy))
    if not (0 <= u <= 1 and 0 <= e <= 1 and F(1, 2) <= a <= 1):
        raise ValueError("先验、风险上限或核实准确率越界")
    return u, e, a


def _summary(u, clean, revised):
    good, bad = (1-u)*clean, u*revised
    return dict(write_clean=clean, write_revised=revised, success=good,
                wrong=bad, coverage=good+bad, risk=bad/(good+bad) if good+bad else None)


def floor_risk(k, upper, accuracy):
    """至多 k 次核实，在最不利先验下非空执行事件的条件风险下界。"""
    u, _, a = _inputs(k, upper, 0, accuracy)
    if u == 1:
        return F(1)
    return _summary(u, a**k, (1-a)**k)["risk"]


def first_hit(k, upper, limit, accuracy):
    """逐历史风险约束。首次满足条件就重新申请许可，不借用旧票据。"""
    u, e, a = _inputs(k, upper, limit, accuracy)
    # t 次后尚未被接纳的有序信号串，按支持原案的次数合并。
    paths = {0: 1}
    clean = revised = F(0)
    for t in range(k+1):
        pending = {}
        for j, copies in paths.items():
            p0 = a**j * (1-a)**(t-j)
            p1 = (1-a)**j * a**(t-j)
            if not (p0 or p1):
                continue
            if (1-e)*u*p1 <= e*(1-u)*p0:
                clean += copies*p0
                revised += copies*p1
            elif t < k:
                for z in (j, j+1):
                    pending[z] = pending.get(z, 0) + copies
        paths = pending
    return _summary(u, clean, revised)


def pooled(k, upper, limit, accuracy):
    """只控制已写入原案的总体条件风险，允许边界信号组以指定概率执行。"""
    u, e, a = _inputs(k, upper, limit, accuracy)
    clean = revised = F(0)
    fractions = {}
    for j in range(k, -1, -1):
        p0 = comb(k, j)*a**j*(1-a)**(k-j)
        p1 = comb(k, j)*(1-a)**j*a**(k-j)
        if not (p0 or p1):
            continue
        # 每次全收该组会消耗的风险余量，可为负。
        cost = (1-e)*u*p1 - e*(1-u)*p0
        slack = e*(1-u)*clean - (1-e)*u*revised
        take = F(1) if cost <= 0 else min(F(1), slack/cost)
        fractions[j] = take
        clean += take*p0
        revised += take*p1
        if take < 1:
            break
    return dict(_summary(u, clean, revised), accepted_fraction=fractions)


def example():
    a, e = F(4, 5), F(1, 10)
    rows = []
    for u in (F(1, 2), F(3, 4)):
        for k in range(5):
            rows.append(dict(upper=u, checks=k, floor=floor_risk(k, u, a),
                             prefix=first_hit(k, u, e, a), pooled=pooled(k, u, e, a)))
    return dict(model="silent_binary", accuracy=a, limit=e, rows=rows)


if __name__ == "__main__":
    print(json.dumps(example(), default=str, sort_keys=True, separators=(",", ":")))
