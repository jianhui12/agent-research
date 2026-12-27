"""Policies see only current values, graph structure and paid observations."""
import importlib
import json
from random import Random
from .commit_bank import key


class View:
    def __init__(self, r):
        self.parent=tuple(r["parent"])
        self.scale=tuple(r["specs"]["D"+str(i)][1] for i in range(7))
        self.digits=tuple(len(str(r['specs']['D'+str(i)][2])) for i in range(7))
        self.old=tuple(r["old"])
        self.oldx=tuple(r["oldx"])
        self.__bank=r["table"]
        self.__checks=r["checks"]
        self.__paid={}
        self.prefix=list(self.old)
        self.tried=[]
        self.accepted=[]
        self.rejected=[]

    def read(self,i,x):
        k=("a",i,x)
        if k not in self.__paid:
            if sum(t[0]=="a" for t in self.__paid)>=10:
                raise RuntimeError("A budget")
            item,=[z for z in self.__bank[i] if z["x"]==x]
            self.__paid[k]=item
        return self.__paid[k]["value"]

    def audit(self,i):
        probe=("a",i,self.oldx[i])
        assert probe in self.__paid and self.__paid[probe]["value"]!=self.old[i]
        k=("q",i,self.oldx[i])
        if k not in self.__paid:
            if sum(t[0]=="q" for t in self.__paid)>=5:
                raise RuntimeError("audit budget")
            self.__paid[k]=self.__checks[str(i)]
        return self.__paid[k]["value"]

    def product(self,i,x):
        # Only expose an intermediate field of an already purchased request.
        item=self.__paid[("a",i,x)]
        try:
            p=json.loads(item["raw"])["product"]
            return p if type(p) is int else None
        except (ValueError,KeyError,TypeError):
            return None

    def billing(self):
        return list(self.__paid),list(self.__paid.values())

    def closure(self,i):
        nodes=[i]
        for j in range(i+1,7):
            if self.parent[j] in nodes:
                nodes.append(j)
        return nodes

    def leaves(self,i):
        return [j for j in self.closure(i) if j>=4]

    def changed(self,i):
        return [j for j in self.leaves(i) if self.prefix[j]!=self.old[j]]


def plan(r,name,shadow=False):
    v=View(r)
    if name not in ("none","root7"):
        for i in range(4,7):
            y=v.read(i,v.oldx[i])
            if y is not None:
                v.prefix[i]=y
    values=v.prefix.copy()
    if name in ("none","v103"):
        return v,values
    if name in ("root","root7","near","random"):
        sources={"root":[0],"root7":[0],"near":sorted(set(v.parent[4:])),
                 "random":[Random(key(r["case"],"random","internal")).randrange(4)]}[name]
        policy=None
    else:
        policy=importlib.import_module(".source"+str(int(name[1:])),__package__)
        sources=range(4)
    covered=set()
    for i in sources:
        if i in covered or (policy and not policy.probe(v,i)):
            continue
        v.tried.append(i)
        y=v.read(i,v.oldx[i])
        if y is None or (policy and y==v.old[i]):
            continue
        if policy and not policy.allow(v,i,y):
            v.rejected.append(i)
            continue
        stage=values.copy()
        stage[i]=y
        scope=v.closure(i)
        for j in scope[1:]:
            stage[j]=v.read(j,stage[v.parent[j]])
            if stage[j] is None:
                break
        else:
            if policy and hasattr(policy,"commit") and not policy.commit(v,i,stage):
                v.rejected.append(i)
                covered.update(scope)
                continue
            values=stage
            v.accepted.append(i)
            covered.update(scope)
            continue
        v.rejected.append(i)
        covered.update(scope)
    if not shadow and policy and hasattr(policy,"protect"):
        for j in range(4,7):
            if any(j in v.closure(i) for i in v.accepted):
                continue
            if v.prefix[j]!=v.old[j] and v.old[j] is not None and policy.protect(v,j):
                # The leaf was staged, not committed. Its old parent version is still live.
                v.prefix[j]=values[j]=v.old[j]
    return v,values
