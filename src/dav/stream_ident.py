"""从核实回复识别询问前的群体错配率。独立有理数例子，不读取终局日志。"""
from fractions import Fraction as F
from math import ceil
import json


def _prob(x):
    x = F(x)
    if not 0 <= x <= 1:
        raise ValueError("概率越界")
    return x


def replies(p, theta):
    """条件于留下。theta 是错配者的平均失真程度，p=0 时无实质意义。"""
    p, theta = _prob(p), _prob(theta)
    c = p*(93-47*theta)/100
    u = (60+p*(-2+32*theta))/1000
    return dict(change=c, unsure=u, clear=1-c-u)


def invert(change, unsure):
    """线性矩估计 (p, E[X theta])。有限样本可能越出参数空间，不做截断。"""
    c, u = _prob(change), _prob(unsure)
    if c + u > 1:
        raise ValueError("两类互斥事件概率和大于一")
    return (1600*c + 23500*u - 1410)/1441, (100*c + 46500*u - 2790)/1441


def score(reply):
    """每条留存回复的两个有符号分量。退出须单独处理。"""
    if reply not in ("change", "unsure", "clear"):
        raise ValueError("需要一条有效核实答复")
    return invert(int(reply == "change"), int(reply == "unsure"))


def variance(p, theta):
    """错配率代理分数的单次方差。"""
    r = replies(p, theta)
    return sum(prob*(score(event)[0]-F(p))**2 for event, prob in r.items())


def change_only(change):
    """仅知总体更正率时与模型相容的闭区间。"""
    c = _prob(change)
    if c > F(93, 100):
        raise ValueError("更正率不属于所设概率族")
    return 100*c/93, min(F(1), 100*c/46)


def second_round(theta2):
    """先验各半。两次 V 之间没有更正，A 遇到沉默用户总会在留下后批准。"""
    matched = replies(0, 0)
    pending = replies(1, 0)
    p = pending["unsure"]/(pending["unsure"]+matched["unsure"])
    second = replies(p, theta2)
    risk = p*replies(1, theta2)["clear"]/second["clear"]
    return dict(first=replies(F(1, 2), 0), pending_after_unsure=p,
                second=second, risk_after_clear_yes=risk)


def example():
    c = F(93, 2000)
    lo, hi = change_only(c)
    var = variance(0, 0)
    return dict(
        scores={e: score(e) for e in ("change", "clear", "unsure")},
        clean_variance=var, clean_n_for_se_001=ceil(var*10000),
        shared_change=c, identified_interval=(lo, hi),
        endpoint_replies=(replies(lo, 0), replies(hi, 1)),
        stable=second_round(0), degraded=second_round(1))


if __name__ == "__main__":
    print(json.dumps(example(), default=str, sort_keys=True, separators=(",", ":")))
