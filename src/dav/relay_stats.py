"""按场景整流配对重抽。差值单位为百分点，不把同流客户当作独立试验。"""
from random import Random
from .renew_stats import bottom


def compare(d, a, b, scenes=None, reps=10000):
    rng = Random(20270101)
    data = []
    names = sorted(d["seeds"]) if scenes is None else scenes
    j = d["fields"].index("early")
    for scene in names:
        x,y = (d["paired"][scene+"/"+arm] for arm in (a,b))
        assert len(x)==len(y)==len(d["seeds"][scene])
        data.append(([r[0] for r in x], [r[0] for r in y],
                     [int(r[j]>0)-int(t[j]>0) for r,t in zip(x,y)],
                     [r[2]-t[2] for r,t in zip(x,y)]))

    def diff(sample):
        avg = tail = premature = err = 0.
        for x,y,p,e in data:
            n = len(x)
            idx = rng.choices(range(n), k=n) if sample else range(n)
            u, v = [x[i] for i in idx], [y[i] for i in idx]
            avg += (sum(u)-sum(v))/n
            tail += bottom(u)-bottom(v)
            premature += sum(p[i] for i in idx)/n
            err += sum(e[i] for i in idx)/n
        c = 100/len(data)
        return avg*c/d["n"], tail*c/d["n"], premature*c, err*c*100/d["n"]

    obs = diff(False)
    out = {}
    for name, val, vals in zip(("mean","tail","any","err10k"),obs,
                                zip(*(diff(True) for _ in range(reps)))):
        ranked = sorted(vals)
        out[name]=[round(z,5) for z in (val,ranked[int(.025*reps)],ranked[int(.975*reps)-1])]
    out["wins"] = sum(i>j for x,y,_,_ in data for i,j in zip(x,y))
    out["ties"] = sum(i==j for x,y,_,_ in data for i,j in zip(x,y))
    return out


def report(d, a, baselines, primary):
    out = {a+"/"+b:compare(d,a,b) for b in baselines}
    for s in sorted(d["seeds"]):
        out[s] = compare(d,a,primary,[s])
    return out
