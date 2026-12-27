"""A shared source, independent sources and ordered two/three-parent joins.

Dispatch records are synthetic. Retrieval, binding and resolution use actual
parameterized SQLite calls. The model can only supply an integer identifier.
"""
from itertools import product as combinations
from hashlib import sha256
from random import Random
from time import monotonic
import json
import sqlite3

from .commit_bank import key
from .wide_bank import call as arithmetic, product, signals
from .wide130 import failed

BATCH={"smoke":(13201,2),"livecheck":(13203,2),"d1":(13261,12),
       "d2":(13262,12),"d3":(13263,16),"hold":(13291,96)}


def task(kind,ep):
    seed,n=BATCH[kind]
    assert 0<=ep<n
    case=1000*seed+ep
    g=Random(case)
    sql=ep%2
    hard=(ep//2)%2
    w={"smoke":3,"livecheck":3,"d1":3,"d2":4,"d3":5,"hold":6+ep//4%2}[kind]
    parents=[[] for _ in range(w+1)]
    parents.extend([0,j+1]+([(j+1)%w+1] if j%2 else []) for j in range(w))
    parents.extend([[w+1+j] for j in range(w)])
    leaves=list(range(2*w+1,3*w+1))
    spec=[]
    for i,ps in enumerate(parents):
        if not ps:
            if i==0:
                s=[g.randint(90,380),g.randint(12,41),g.randint(1,99)] if hard else [g.randint(14,89),g.randint(2,8),g.randint(1,49)]
            else:
                s=[g.randint(40,220) if hard else g.randint(9,60),
                   g.choice((1,2,3,7,12)) if hard else g.choice((1,1,2,3)),g.randint(1,79)]
        else:
            s=[None,g.randint(1,3 if hard else 2),g.randint(1,399 if hard else 59)]
        spec.append(s)
    priority=g.randrange(w)
    return dict(case=case,episode=ep,w=w,n=3*w+1,parents=parents,leaves=leaves,
                spec=spec,tier="hard" if hard else "regular",family="sql" if sql else "math",
                weight=[1+int(j==priority) for j in range(w)],budgets=[2*(2*w+1),2*w+1])


def path(xs):
    return ".".join(str(x) for x in xs)


class Tools:
    def __init__(self,t):
        self.t=t
        self.calls=0
        self.seconds=0.
        self.db=None
        if t["family"]=="sql":
            self.db=sqlite3.connect(":memory:")
            self.db.execute("CREATE TABLE desk(stage INTEGER,route TEXT,id INTEGER,zone TEXT,state TEXT,band TEXT,tag TEXT,PRIMARY KEY(stage,route,id))")
            self.loaded=set()

    def close(self):
        if self.db is not None:
            self.db.close()

    def query(self,i,route):
        start=monotonic()
        self.calls+=1
        if (i,route) not in self.loaded:
            g=Random(f'{self.t["case"]}/{i}/{route}')
            hard=self.t["tier"]=="hard"
            right=1 if not hard else g.choice((2,3,4))
            count=7 if hard else 4
            rows=[]
            tags=g.sample(["LARK","LOFT","LAVA","LAMP","LACE","LYNX","LINX","LENS","LIME","LIFT","LUNA"],count)
            for j in range(count):
                zone,state=("E","open") if j<right else g.choice((("W","open"),("E","held"),("W","held")))
                rows.append((zone,state,g.choice(("red","blue","gold")),tags[j]))
            g.shuffle(rows)
            self.db.executemany("INSERT INTO desk VALUES (?,?,?,?,?,?,?)",
                [(i,route,j+1,*row) for j,row in enumerate(rows)])
            self.loaded.add((i,route))
        rows=self.db.execute("SELECT id,zone,state,band,tag FROM desk WHERE stage=? AND route=? ORDER BY id",
                             (i,route)).fetchall()
        self.seconds+=monotonic()-start
        return rows

    def join(self,i,xs):
        if self.db is not None:
            # The ordered parent tuple is the compound routing key.
            return self.query(i+self.t["w"],path(xs))
        start=monotonic()
        self.calls+=1
        merged=None if None in xs else sum(xs)
        self.seconds+=monotonic()-start
        return merged


def eligible(rows):
    return [row[0] for row in rows if row[1:3]==("E","open")]


def prompt(rows,role):
    desc="id zone state band tag\n"+"\n".join(" ".join(map(str,z)) for z in rows)
    if role=="initial":
        return ("Choose the dispatch desk in zone E with state open. Prefer gold, then red, "
                "then blue. Break ties by the alphabetically earliest tag.\n"+desc+
                "\nReturn the chosen id as JSON integer result. /no_think")
    instruction=("Re-check from scratch. " if role=="check" else "")
    return (instruction+"Filter the table: keep only zone E AND state open. Among those "
            "choose the first available band in this exact priority list: gold > red > blue. "
            "Within that band sort tags A to Z and take the first. Ignore other rows.\n"+
            desc+"\nReturn JSON with the selected id as integer result. /no_think")


def resolve(t,i,xs,tool,ask,initial=False,joined=None):
    # Returns the model choice and public weak checks, never the target.
    role="initial" if initial else "a"
    if t["family"]=="sql":
        rows=joined if xs else tool.query(i,"")
        valid=eligible(rows)
        value=ask(role,i,tuple(xs),rows)["value"]
        if not initial and value not in valid:
            value=ask("check",i,tuple(xs),rows[::-1])["value"]
        return value,{"alarm":value not in valid,"choices":len(valid)}
    x=joined if xs else t["spec"][i][0]
    _,b,c=t["spec"][i]
    a=ask(role,i,tuple(xs),x)
    y=a["value"]
    if not initial:
        p=product(a)
        bad=signals(p,y,c)
        if bad[0] or bad[2]:
            y1=ask("add",i,tuple(xs),p)["value"]
            if y1 is not None:
                y=y1
            if failed(p,y1,c):
                y2=ask("add2",i,tuple(xs),p)["value"]
                if not failed(p,y2,c):
                    y=y2
    alarm=(y is None or x is None or y<=x or
           any((y%d-(x%d)*(b%d)-c%d)%d for d in (9,10)))
    return y,{"alarm":alarm,"choices":0}


def response(w,t,role,i,parents,arg):
    if t["family"]=="math":
        z=arithmetic(w,t,role,i,arg)
    else:
        text=prompt(arg,role)
        seed=key(t["case"],role,"D"+str(i),1 if role=="initial" else 2)
        z=w.infer(text,False,seed)
        z.update(seed=seed,prompt=text,role=role,i=i)
    return dict(z,parents=list(parents))


def signature(role,i,parents,arg):
    return role,i,tuple(parents),arg if role in ("add","add2") else None


def request_key(z):
    return signature(z["role"],z["i"],z["parents"],z.get("x"))


def initialize(w,t):
    start=monotonic()
    tool=Tools(t)
    log=[]
    old=[]
    meta=[]
    def ask(*args):
        z=response(w,t,*args)
        log.append(z)
        return z
    wth=t["w"]
    try:
        for i in list(range(wth+1))+t["leaves"]:
            xs=[old[j] for j in t["parents"][i-wth]] if i in t["leaves"] else []
            joined=tool.join(i-wth,xs) if xs else None
            y,e=resolve(t,i,xs,tool,ask,True,joined)
            old.append(y)
            meta.append(dict(e,cost=log[-1]["seconds"],tokens=log[-1]["input"]+log[-1]["output"]))
        return dict(old=old,meta=meta,init=log,online_new=len(log),init_s=monotonic()-start,
                    init_tool=tool.calls)
    finally:
        tool.close()


def build(ep,w,kind):
    start=monotonic()
    t=task(kind,ep)
    r=initialize(w,t)
    cache={}
    tool=Tools(t)
    def ask(*args):
        k=signature(*args)
        if k not in cache:
            cache[k]=response(w,t,*args)
        return cache[k]
    try:
        width=t["w"]
        opts=[]
        for i in range(width+1):
            y,_=resolve(t,i,[],tool,ask)
            opts.append(list(dict.fromkeys([r["old"][i],y])))
        for leaf in t["leaves"]:
            j=leaf-width
            for xs in combinations(*(opts[k] for k in t["parents"][j])):
                resolve(t,leaf,xs,tool,ask,joined=tool.join(j,xs))
    finally:
        tool.close()
    table=list(cache.values())
    return dict(**t,**r,table=table,additional=len(table),seconds=monotonic()-start,
                invalid=sum(z["invalid"] for z in r["init"]+table))
