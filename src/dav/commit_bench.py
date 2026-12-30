"""冻结后一次运行。开发、校准和正式实验不共享客户键，不加载语言模型。"""
from collections import Counter
import json
from math import exp, lgamma, log, sqrt

from .commit_cert import (ARMS, CAL, DELTA, LIMIT, N_CAL, certify, decisions,
                          develop, select, signature)
from .commit_fit import DEV, HORIZONS, N_DEV, episode, name, samples
from .commit_plan import estimate

TEST = dict(standard=115211, rush=115212, acquiescent=115213, shift=115214)
N_TEST = 8192
REFERENCES = tuple(a for a in ARMS if a != "v52")


def sign_p(win, loss):
    n, k = win+loss, min(win, loss)
    if not n or win == loss:
        return 1.
    # 对称二项左尾。计算相对于末项的比，最终才取指数。
    s = term = 1.
    for j in range(k, 0, -1):
        term *= j/(n-j+1)
        s += term
        if term < 1e-16*s:
            break
    lp = lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)-n*log(2)+log(2*s)
    return min(1., exp(lp))


def contrast(rows):
    # 按预算独立生成，等额抽样。区间对三层的均值差加权。
    win, loss, n = (sum(c[key] for c in rows) for key in ("win", "loss", "n"))
    d = (win-loss)/n
    var = sum(c["n"]**2 * ((c["win"]+c["loss"])/c["n"]
              - ((c["win"]-c["loss"])/c["n"])**2)/(c["n"]-1) for c in rows)/n**2
    margin = 1.959964*sqrt(max(0, var))
    return dict(win=win, tie=n-win-loss, loss=loss, delta=d,
                ci=[d-margin, d+margin], p_symmetric=sign_p(win, loss))


def score(regime, seed, n, rules, dev, extra):
    overall = {a: Counter() for a in ARMS}
    by_h = {h: {a: Counter() for a in ARMS} for h in HORIZONS}
    matched = {a: {h: Counter() for h in HORIZONS} for a in REFERENCES}
    paths = {name(g): Counter(n=0, direct=0, wrong=0, early=0, success=0)
             for g in dev}
    forecasts = Counter()
    for args in samples(seed, n, regime):
        h = args[-1]
        done = {}
        for a, rule in rules.items():
            g, m = episode(args, rule.table, rule.renew, rule.fused)
            m["n"] = 1
            overall[a].update(m)
            by_h[h][a].update(m)
            done[a] = m
            if a == "v52" and g is not None:
                w = rule.word(g)
                path = paths[name(g)]
                path.update({key: m[key] for key in path})
                if m["direct"]:
                    if not signature(w):
                        raise RuntimeError("uncertified direct execution")
                    row = extra.get(g, dev[g])[w]
                    pred = estimate(row)
                    naive = (dev[g]["A"]["hidden"]+.5)/(dev[g]["A"]["n"]+1)
                    forecasts["direct_n"] += 1
                    forecasts["conditional_sq"] += (pred-m["wrong"])**2
                    forecasts["prior_sq"] += (naive-m["wrong"])**2
            # now 的所有披露均为首次完整即披露，允许单独测量审批前的预测。
            if a == "now" and g is not None:
                row = dev[g]["A"]
                forecasts["offered"] += 1
                for label in ("early", "hidden"):
                    pred = (row[label]+.5)/(row["n"]+1)
                    forecasts[label+"_sq"] += (pred-m["early"])**2
                    forecasts[label+"_sum"] += pred
        for a in REFERENCES:
            d = done["v52"]["success"]-done[a]["success"]
            matched[a][h].update(n=1, win=int(d > 0), loss=int(d < 0))
    if sum(c["wrong"] for c in paths.values()) != overall["v52"]["wrong"]:
        raise RuntimeError("unassigned error")
    return dict(overall=overall, by_h=by_h, paths=paths, forecasts=forecasts,
                paired={a: contrast(list(cs.values())) for a, cs in matched.items()})


def run():
    if len({DEV, CAL, *TEST.values()}) != 2+len(TEST):
        raise ValueError("split collision")
    dev, extra = develop()
    cert = certify()
    rules = select(dev, extra, cert)
    return dict(development=[DEV, N_DEV], calibration=[CAL, N_CAL], seeds=TEST,
                per_horizon=N_TEST, arms=ARMS, delta=DELTA, limit=LIMIT,
                m=sum(map(len, cert.values())),
                unmerged=sum(signature(w) is not None for rs in dev.values() for w in rs)
                + len(extra), decisions=decisions(dev, extra, cert, rules),
                regimes={k: score(k, s, N_TEST, rules, dev, extra) for k, s in TEST.items()})


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
