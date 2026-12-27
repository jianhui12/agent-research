"""Never pass hidden labels, unqueried suggestions or the archive to the runtime policy."""
from collections import defaultdict
from random import Random

from .tau_bank import key
from .tau_tasks import seed
from .tau_metric import q90


def observe(row):
    return dict({k:row[k] for k in ("id","x","v","k","domain","support","scope") if k in row},links=row.get("links",[]))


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


class V155(Policy):
    @staticmethod
    def shape(o,i,j):
        x,y=o["x"][i],o["x"][j]
        return x["op"]==y["op"],sorted([x["kind"],y["kind"]])

    def interaction(self,i,j,post=False):
        want=self.shape(self.o,i,j)
        total=mass=0.
        for r in self.cal.rows:
            if r["k"]<2:
                continue
            v,s=r["v"],r["scores"]
            ans=r["reviews"][self.role]
            for u in range(len(v)):
                for w in range(u):
                    if self.shape(r,u,w)!=want:
                        continue
                    a,b=ans[u]["value"],ans[w]["value"]
                    change=a not in (None,v[u]) and b not in (None,v[w])
                    unit=2/(len(v)*(len(v)-1))
                    if change or not post:
                        mass+=unit
                    if change:
                        def y(d):
                            return s[key(apply(v,d))]["y"]
                        total+=unit*(y({u:a,w:b})-y({u:a})-y({w:b})+y({}))
        return total/(1+mass)

    def priority(self,i,left):
        if self.o["k"]==1:
            return self.net(i)
        if self.seen:
            j=next(iter(self.seen))
            return self.net(i)+(self.interaction(i,j) if self.seen[j] not in (None,self.o["v"][j]) else 0)
        return self.net(i)+max([0.]+[self.net(j)+self.interaction(i,j) for j in self.order if j!=i])

    def commit(self,i,z):
        single=super().commit(i,z)
        changed=[j for j,a in self.seen.items() if a not in (None,self.o["v"][j])]
        if len(changed)!=2:
            return single
        j,k=changed
        choices=[(0.,{}),(self.net(j,True),{j:self.seen[j]}),(self.net(k,True),{k:self.seen[k]}),
                 (self.net(j,True)+self.net(k,True)+self.interaction(j,k,True),self.seen)]
        return apply(self.o["v"],max(choices,key=lambda t:t[0])[1])


class V156(Policy):
    def __init__(self,cal,arm,o):
        super().__init__(cal,arm,o)
        self.bundle=self.propose()

    def propose(self):
        plans=[]
        for group in self.o.get("links",[]):
            for target in sorted(set(group[0][1])):
                need={i:target_values.index(target) for i,target_values in group
                      if target_values[self.o["v"][i]]!=target}
                if 0<len(need)<=self.o["k"] and len(need)<len(group):
                    plans.append((len(need),-len(group),target,need))
        return min(plans,key=lambda t:t[:3])[-1] if plans else {}

    def query(self,left):
        if not self.bundle:
            return super().query(left)
        if any(v!=self.bundle[i] for i,v in self.seen.items()):
            return None
        return next(((i,self.role) for i in self.bundle if i not in self.seen),None)

    def commit(self,i,z):
        if not self.bundle:
            return super().commit(i,z)
        self.seen[i]=z
        v=self.o["v"]
        return apply(v,self.bundle) if self.seen==self.bundle else v


class V157(V156):
    def propose(self):
        ranked=[]
        support=self.o.get("support",{})
        for group in self.o.get("links",[]):
            for target in sorted(set(group[0][1])):
                change={i:v.index(target) for i,v in group if v[self.o["v"][i]]!=target}
                if not 0<len(change)<=self.o["k"] or len(change)==len(group):
                    continue
                gain=sum(support[i][z]-support[i][self.o["v"][i]] for i,z in change.items() if i in support)
                if gain>=0:
                    ranked.append(((len(change),-gain),change))
        if not ranked:
            return {}
        best=min(s for s,_ in ranked)
        options=[c for s,c in ranked if s==best]
        return options[0] if all(c==options[0] for c in options) else {}


class V158(Policy):
    def __init__(self,cal,arm,o):
        super().__init__(cal,arm,o)
        self.group={}
        if o["k"]<2:
            return
        for group in sorted(o.get("links",[]),key=len,reverse=True):
            sides={}
            for i,v in group:
                sides.setdefault(v[o["v"][i]],i)
            if len(sides)==2 and len(group)<=2*o["k"]:
                self.group=dict(group)
                self.reps=list(sides.values())
                break

    def query(self,left):
        if not self.group:
            return super().query(left)
        return self.reps[len(self.seen)],self.role

    def commit(self,i,z):
        if not self.group:
            return super().commit(i,z)
        self.seen[i]=z
        v=self.o["v"]
        if len(self.seen)!=2 or None in self.seen.values():
            return v
        targets={self.group[j][y] for j,y in self.seen.items()}
        if len(targets)!=1:
            return v
        target=targets.pop()
        moves={j:values.index(target) for j,values in self.group.items() if values[v[j]]!=target}
        return apply(v,moves) if len(moves)<=self.o["k"] else v


class V159(V158):
    def commit(self,i,z):
        proposal=super().commit(i,z)
        if not self.group:
            return proposal
        return apply(self.o["v"],{j:proposal[j] for j in self.seen})


class V160(V158):
    def query(self,left):
        return super().query(left) if self.group else None


class V161(V160):
    @staticmethod
    def score(v,u,seen):
        return 1/(1+sum(v[i]!=x and i not in seen for i,x in enumerate(u)))

    @classmethod
    def cutoff(cls,cal):
        harmful=defaultdict(lambda:-1.)
        for r in cal.rows:
            group=r["group"]
            harmful[group]=max(harmful[group],-1.)
            p=V160(cal,"v160",observe(r))
            if not p.group:
                continue
            for i in p.reps:
                u=p.commit(i,r["reviews"]["other"][i]["value"])
            v=r["v"]
            s=r["scores"]
            if u!=v and s[key(v)]["y"] and not s.get(key(u),{}).get("y",0):
                harmful[group]=max(harmful[group],cls.score(v,u,p.seen))
        rank=(9*(len(harmful)+1)+9)//10
        return (sorted(harmful.values())+[float("inf")])[rank-1]

    def commit(self,i,z):
        u=super().commit(i,z)
        v=self.o["v"]
        if u==v or self.score(v,u,self.seen)>self.cutoff(self.cal):
            return u
        return v


class V162(V158):
    def __init__(self,cal,arm,o):
        super().__init__(cal,arm,o)
        self.providers=[arm] if arm in ("qwen","mistral") else ["other","mistral","qwen","same"]
        self.sources={}

    def value(self,i,role,post=False):
        g,h=self.cal.rates(self.o,i,role,post)
        return g-h

    def choose(self,avail,left):
        return max(((i,a) for i in avail for a in self.providers),
                   key=lambda t:self.value(*t))

    def query(self,left):
        avail=[self.reps[len(self.seen)]] if self.group else [i for i in self.order if i not in self.seen]
        choice=self.choose(avail,left)
        if choice is not None:
            i,a=choice
            self.sources[i]=a
        return choice

    def keep(self,i):
        return self.value(i,self.sources[i],True)>0


class V163(V162):
    def value(self,i,role,post=False):
        mass=diff=0.
        for r in self.cal.rows:
            if r["domain"]!=self.o["domain"] or role not in r["reviews"]:
                continue
            v,s=r["v"],r["scores"]
            for j,z in enumerate(r["reviews"][role]):
                if bucket(r,j)!=bucket(self.o,i):
                    continue
                change=z["value"] not in (None,v[j])
                if change or not post:
                    mass+=1/len(v)
                if change:
                    u=apply(v,{j:z["value"]})
                    diff+=(s[key(u)]["y"]-s[key(v)]["y"])/len(v)
        return (diff+super().value(i,role,post))/(1+mass)


class V164(V163):
    def keep(self,i):
        if not super().keep(i):
            return False
        source=self.sources[i]
        gains=harms=0
        for r in self.cal.rows:
            v,s=r["v"],r["scores"]
            for j,z in enumerate(r["reviews"].get(source,[])):
                if (r["x"][j]["name"]!=self.o["x"][i]["name"] or
                        bucket(r,j)!=bucket(self.o,i) or z["value"] in (None,v[j])):
                    continue
                u=apply(v,{j:z["value"]})
                diff=s[key(u)]["y"]-s[key(v)]["y"]
                gains+=diff>0
                harms+=diff<0
        return not (harms and not gains)


class V165(V164):
    challenge=None

    def revoke(self,i,other):
        source=self.sources[i]
        total=gain=0.
        for r in self.cal.rows:
            v,s=r["v"],r["scores"]
            if other not in r["reviews"]:
                continue
            for j,z in enumerate(r["reviews"][source]):
                if bucket(r,j)!=bucket(self.o,i) or z["value"] in (None,v[j]):
                    continue
                total+=1/len(v)
                if r["reviews"][other][j]["value"]==v[j]:
                    u=apply(v,{j:z["value"]})
                    gain+=(s[key(v)]["y"]-s[key(u)]["y"])/len(v)
        return gain/(1+total)

    def query(self,left):
        if self.group or not self.seen:
            return super().query(left)
        i=next(iter(self.seen))
        if self.seen[i] in (None,self.o["v"][i]) or not self.keep(i):
            return super().query(left)
        remaining=[j for j in self.order if j not in self.seen]
        best=max([0.]+[self.value(j,a) for j in remaining for a in self.providers])
        gain,a=max((self.revoke(i,a),a) for a in self.providers if a!=self.sources[i])
        if gain>best:
            self.challenge=i
            return i,a
        return super().query(left)

    def commit(self,i,z):
        if self.challenge is not None:
            v=self.o["v"]
            return v if z==v[i] else apply(v,self.seen)
        return super().commit(i,z)


class V166(V164):
    def query(self,left):
        if self.group:
            return super().query(left)
        avail=[j for j in self.order if j not in self.seen]
        while avail:
            j,a=self.choose(avail,left)
            self.sources[j]=a
            if self.keep(j):
                return j,a
            avail.remove(j)
        return None


class V167(V164):
    schedule=None

    def query(self,left):
        if self.group:
            return super().query(left)
        if self.schedule is None:
            self.schedule=[]
            avail=list(self.order)
            for _ in range(self.o["k"]):
                j,a=self.choose(avail,left)
                self.sources[j]=a
                if self.keep(j):
                    self.schedule.append((j,a))
                avail.remove(j)
        return self.schedule.pop(0) if self.schedule else None


class V168(V166):
    def commit(self,i,z):
        u=super().commit(i,z)
        v=self.o["v"]
        for group in self.o.get("links",[]):
            def spread(state):
                return len({mapping[state[j]] for j,mapping in group})
            if spread(v)==1 and spread(u)>1:
                return getattr(self,"safe",v)
        self.safe=u
        return u


class V169(V164):
    def commit(self,i,z):
        proposal=super().commit(i,z)
        v=self.o["v"]
        for j,matrix in self.o.get("scope",{}).items():
            if not matrix[v[j]][proposal[j]]:
                return getattr(self,"last_safe",v)
        self.last_safe=proposal
        return proposal


class V170(V169):
    schedule=None

    def query(self,left):
        if self.group:
            return super().query(left)
        if self.schedule is None:
            self.schedule=[]
            avail=list(self.order)
            for _ in range(self.o["k"]):
                j,a=self.choose(avail,left)
                self.sources[j]=a
                matrix=self.o.get("scope",{}).get(j)
                old=self.o["v"][j]
                feasible=matrix is None or any(ok and z!=old for z,ok in enumerate(matrix[old]))
                if self.keep(j) and feasible:
                    self.schedule.append((j,a))
                avail.remove(j)
        return self.schedule.pop(0) if self.schedule else None


class V171(V169):
    def empirical(self,first,second,left,condition=None):
        i,a=first
        total=effect=0.
        for r in self.cal.rows:
            if r["domain"]!=self.o["domain"] or a not in r["reviews"]:
                continue
            scores,v=r["scores"],r["v"]
            for u,ans in enumerate(r["reviews"][a]):
                if bucket(r,u)!=bucket(self.o,i):
                    continue
                changed=ans["value"] not in (None,v[u])
                if condition is not None and changed!=condition:
                    continue
                x=apply(v,{u:ans["value"]}) if changed else v
                cost=ans["cost"]+(scores[key(x)]["cost"] if changed else 0.)
                if second is None:
                    total+=1/len(v)
                    if cost<=left:
                        effect+=(scores[key(x)]["y"]-scores[key(v)]["y"])/len(v)
                    continue
                j,b=second
                if r["k"]<2 or b not in r["reviews"]:
                    continue
                for w,z in enumerate(r["reviews"][b]):
                    if u==w or bucket(r,w)!=bucket(self.o,j):
                        continue
                    weight=1/(len(v)*(len(v)-1))
                    total+=weight
                    if z["value"] in (None,v[w]):
                        continue
                    y=apply(x,{w:z["value"]})
                    dt=z["cost"]+scores[key(y)]["cost"]
                    if dt+(cost if condition is None else 0.)<=left:
                        effect+=weight*(scores[key(y)]["y"]-scores[key(x)]["y"])
        return effect/(1+total)

    def choose(self,avail,left):
        if self.group:
            return super().choose(avail,left)
        pool=[(i,a) for i in avail for a in self.providers]
        if not pool:
            return None
        # Compress identical slot types. A second occurrence is enough for K=2.
        kept=[]
        counts=defaultdict(int)
        for i,a in pool:
            label=(bucket(self.o,i),a)
            if counts[label]<2:
                kept.append((i,a))
            counts[label]+=1
        def score(first):
            if self.seen:
                i=next(iter(self.seen))
                changed=self.seen[i] not in (None,self.o["v"][i])
                return self.empirical((i,self.sources[i]),first,left,changed)
            direct=self.empirical(first,None,left)
            if self.o["k"]<2:
                return direct
            return direct+max([0.]+[self.empirical(first,q,left) for q in kept if q[0]!=first[0]])
        value,choice=max(((score(p),p) for p in kept),key=lambda t:t[0])
        return choice if value>0 else None


def make_policy(cal,arm,o):
    if arm=='v171':
        return V171(cal,arm,o)
    if arm=='v170':
        return V170(cal,arm,o)
    if arm=='v169':
        return V169(cal,arm,o)
    if arm=='v168':
        return V168(cal,arm,o)
    if arm=='v167':
        return V167(cal,arm,o)
    if arm=='v166':
        return V166(cal,arm,o)
    if arm=='v165':
        return V165(cal,arm,o)
    if arm=='v164':
        return V164(cal,arm,o)
    if arm=='v163':
        return V163(cal,arm,o)
    if arm=='v161':
        return V161(cal,arm,o)
    if arm=='v160':
        return V160(cal,arm,o)
    if arm=='v159':
        return V159(cal,arm,o)
    if arm=='v158':
        return V158(cal,arm,o)
    if arm=='v157':
        return V157(cal,arm,o)
    if arm=='v156':
        return V156(cal,arm,o)
    if arm=='v155':
        return V155(cal,arm,o)
    if arm=='v154':
        return V154(cal,arm,o)
    if arm=='v153':
        return V153(cal,arm,o)
    if arm in ("qwen","mistral","v162"):
        return V162(cal,arm,o)
    return Policy(cal,arm,o)
