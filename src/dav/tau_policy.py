"""Never pass hidden labels, unqueried suggestions or the archive to the runtime policy."""
from collections import defaultdict
from random import Random

from .tau_bank import key
from .tau_tasks import seed
from .tau_metric import q90


def observe(row):
    return {k:row[k] for k in ("id","x","v","k","domain")}


def apply(v,updates):
    return [updates.get(i,z) for i,z in enumerate(v)]


def bucket(o,i):
    s=o["x"][i]
    return s["kind"],o["v"][i] if s["kind"]=="gate" else -1


class Calibration:
    def __init__(self,rows):
        self.mass=defaultdict(lambda:[0.,0.,0.,0.])
        self.rows=rows
        timings=[]
        for r in rows:
            o=observe(r)
            v=r["v"]
            baseline=r["scores"][key(v)]
            for role,ans in r["reviews"].items():
                for i,z in enumerate(ans):
                    timings.append(z["cost"])
                    w=1/len(ans)
                    b=self.mass[role,bucket(o,i)]
                    b[0]+=w
                    if z["value"] is None or z["value"]==v[i]:
                        continue
                    y=r["scores"][key(apply(v,{i:z["value"]}))]["y"]
                    b[1]+=w
                    b[2]+=w*(y>baseline["y"])
                    b[3]+=w*(y<baseline["y"])
        self.deadline=q90(timings)+q90([r["scores"][key(r["v"])]["cost"] for r in rows])

    def rates(self,o,i,role,post=False):
        n,d,g,h=self.mass[role,bucket(o,i)]
        return g/((d if post else n)+1),h/((d if post else n)+1)


class Policy:
    def __init__(self,cal,arm,o):
        self.cal,self.arm,self.o=cal,arm,o
        self.role="same" if arm=="self" else "other"
        self.seen={}
        self.order=list(range(len(o["v"])))
        Random(seed(o["id"],15219,"lottery")).shuffle(self.order)

    def net(self,i,post=False):
        g,h=self.cal.rates(self.o,i,self.role,post)
        return g-h

    def priority(self,i,left):
        return self.net(i)

    def query(self,left):
        avail=[i for i in self.order if i not in self.seen]
        if self.arm=="random":
            return avail[0],self.role
        return max(avail,key=lambda i:self.priority(i,left)),self.role

    def keep(self,i):
        return self.arm=="overwrite" or self.net(i,True)>0

    def commit(self,i,z):
        self.seen[i]=z
        return apply(self.o["v"],{j:v for j,v in self.seen.items()
                     if v is not None and self.keep(j)})


class V153(Policy):
    def query(self,left):
        def lower(i):
            b=bucket(self.o,i)
            values=defaultdict(float)
            for r in self.cal.rows:
                v=r["v"]
                scores=r["scores"]
                for j,z in enumerate(r["reviews"][self.role]):
                    if bucket(r,j)==b and z["value"] is not None:
                        u=apply(v,{j:z["value"]})
                        values[r["group"]]+=(scores[key(u)]["y"]-scores[key(v)]["y"])/len(v)
            return sum(values.values())-max([0.]+list(values.values()))
        possible=[i for i in self.order if i not in self.seen and lower(i)>1e-10]
        return (max(possible,key=self.net),self.role) if possible else None


class V154(Policy):
    def net(self,i,post=False):
        b=bucket(self.o,i)
        total=diff=0.
        for r in self.cal.rows:
            if r["domain"]!=self.o["domain"]:
                continue
            v,s=r["v"],r["scores"]
            for j,z in enumerate(r["reviews"][self.role]):
                if bucket(r,j)!=b:
                    continue
                ok=z["value"] is not None and z["value"]!=v[j]
                if not post or ok:
                    total+=1/len(v)
                if ok:
                    u=apply(v,{j:z["value"]})
                    diff+=(s[key(u)]["y"]-s[key(v)]["y"])/len(v)
        return (diff+super().net(i,post))/(1+total)


def make_policy(cal,arm,o):
    if arm=='v154':
        return V154(cal,arm,o)
    if arm=='v153':
        return V153(cal,arm,o)
    return Policy(cal,arm,o)
