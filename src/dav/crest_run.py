"""等额付费下的带时效恢复、历史证书和写入后报警。"""
from collections import Counter,deque
from concurrent.futures import ProcessPoolExecutor
from math import log,log1p
from random import Random
from .panel_agent import Agent
from .renew_run import Window,session
from .renew_bound import limit
from .tide_run import Channel,run_one as prior,FIELDS,emit,Pool
from .tide_dialog import DialogWorld
from .tide_risk import Ledger
from .crest_watch import Watch,Gap
from .crest_cadence import POST, schedule, PRE

LAG=8
ADDED=("audit","probe","expired","fresh2","hist","pair","stopped","audit_alarm",
       "gap_alarm","after","wrong_after","selected","hidden_error","safe_wait",
       "precheck","incomplete","open_ok","limited","spent_at_gap","caught","price","new_open","bursts")
SCENES=("stable","slow","restart","mismatch","blind","late","return","chronic","corrupt")
ARMS=("mix","serial","fast","fixed","offline","split","watch","loose","target")+POST


def world(scene,seed,n):
    if scene=="offset":
        r=Random("crest119/offset/"+str(seed))
        risk=[0.]*n
        for a in (0,n//2):
            start=a+r.randint(1650,1920)
            end=start+r.randint(1250,3500)
            risk[start:end]=[.30]*(end-start)
        return [0,n//2,n],risk,Channel("hide",seed,n)
    if scene not in SCENES: raise ValueError("scenario")
    r=Random("crest116/time/"+str(seed))
    mode={"mismatch":"hide","blind":"blind","corrupt":"hide","return":"hide"}.get(scene,"matched")
    ch=Channel(mode,seed,n)
    cuts=[0,n//2,n] if scene in ("restart","mismatch","blind","slow") else [0,n]
    risk=[0.]*n
    for j,(a,b) in enumerate(zip(cuts,cuts[1:])):
        start=a
        end=a+r.randint(180,5300)
        p=r.choice((.16,.22,.30))
        if scene=="stable": continue
        if scene=="slow": start+=r.randint(100,1100)
        if scene in ("late","return","corrupt"):
            start=r.randint(n//4,n//2)
            end=start+r.randint(1300,4800)
        if scene=="chronic": end=b
        for u in range(start,min(b,end)):
            risk[u]=min(p,(u-start)*.00016) if scene=="slow" else p
    return cuts,risk,ch


def gate_value(t,end,x):
    d=max(0.,.10-.00016*(end-t))
    alt=min(d,.003)
    return log(alt/d) if x and d else log1p(-alt)-log1p(-d)


def run(job,tail=None,diagnostic=None):
    scene,seed,n,quota,arm,price=job
    if arm not in ARMS or price not in (5,6,8,12) or n<3000:
        raise ValueError("job")
    if arm in ("mix","serial"):
        values=prior((scene,seed,n,quota,arm,"dialog"),world)
        return values+[None]*len(ADDED)
    cuts,risk,ch=world(scene,seed,n)
    budget=4*quota
    b=Ledger()
    b.n=b.closed=b.upper=8192
    b.lam=0.
    s=Counter(n=n,n0=8192,price=price)
    rng=Random(f"tide103/history/{seed}")
    pool=Pool(seed)
    for i in range(-8192,0):
        x=rng.random()<.006
        pool.free.append((i,None,x))
        s["old_wrong"]+=int(x)
    agent=Agent("cautious",n,quota)
    view=agent.ledger=Window(quota)
    gap=Gap()
    pending=deque()
    monitor=None
    halt=False
    opened=False
    epoch=attempt=block=0
    again=deadline=reg=0
    score=0.
    until=cuts[1]
    credit=0
    origin=0
    fail=0
    suffix=deque()
    def afford(fee):
        return s["used"]+fee<=budget

    def check():
        x=s["old_wrong"]+s["wrong"]
        if x>b.upper+1e-7: s["miss"]=1
        if x>limit(b.n): s["violate"]=1
        if b.n>=11655:
            s["warm"]=1
            if x>.1*b.n: s["over"]=1

    def review(joint):
        nonlocal credit
        fee=1 if joint else price
        if not pool.free or not afford(fee): return False
        z=b.review(1.,2.4)
        idx,_,x=pool.pick(True)
        b.settle(z,x if scene!='corrupt' or idx<0 else False)
        s["used"]+=fee
        s["hist"]+=1
        s["pair"]+=int(joint)
        credit-=int(joint)
        check()
        return True

    def labels(i,x):
        y,c=ch.pair(i,x)
        truth=int(x and scene!="corrupt")
        return truth,y,c

    def observe(z):
        if gap.add(*z) and not s["gap_alarm"]:
            s["gap_alarm"]=1
            s["spent_at_gap"]=s["used"]
        s["selected"]+=z[0]
        s["hidden_error"]+=int(z[0] and not z[1])

    def settle(t):
        nonlocal halt
        if b.closed==b.n: return
        m=b.n-b.closed
        if not afford(price):
            b.skip()
            pool.free.extend(pool.batch)
            pool.batch=[]
            check()
            return
        rec=b.batch(1.)
        i,g,truth=pool.pick(False)
        z=labels(i,truth)
        b.settle(rec,z[0])
        s["fresh2"]+=1
        s["used"]+=price
        agent.trust.observe(t,i,1/m,g,"bad" if z[0] else "clean")
        monitor.add(*z)
        observe(z)
        if arm in POST:
            if z[0]:
                suffix.clear()
                if arm not in ("quiet","short"):
                    suffix.extend(schedule(arm))
                    s["bursts"]+=1
            elif suffix: suffix.popleft()
        if monitor.risk and arm not in ("offline","quiet"):
            if not halt:
                s["audit_alarm"]+=1
                if diagnostic is not None:
                    diagnostic.trigger(pool.free,labels)
            halt=True
        check()
    def clear():
        s["expired"]+=len(pending)
        pending.clear()

    for t in range(n):
        if t==0 or t==until or halt:
            settle(t)
            if t==until:
                block+=1
                until=cuts[block+1]
            clear()
            suffix.clear()
            opened=halt=False
            epoch+=1
            attempt=fail=0
            reg=t
            credit=64
            deadline=0
            again=t+(1640 if arm=="fixed" or arm in PRE else 0)
        bad=risk[t]>=.1
        s["bad_n"]+=int(bad)
        if not opened and deadline and t>deadline:
            clear()
            deadline=0
            fail+=1
            again=t+min(3072,384*2**min(3,fail-1))
        if not opened and pending and pending[0][0]==t:
            _,stamp,z=pending.popleft()
            s["caught"]+=1
            observe(z)
            score+=gate_value(stamp,deadline,z[0])
            if score>=0:
                clear()
                while b.cash<120 and review(False): pass
                if b.allowed():
                    opened=True
                    s["opens"]+=1
                    monitor=Watch(s["opens"])
                    if bad:
                        s["dangerous"]+=1
                        s["new_open"]+=int(min(risk[reg:t+1])<.10)
                    else: s["open_ok"]+=1
                    origin=int(not bad)
                else:
                    deadline=0
                    again=n
            elif z[0] and score<-4:
                clear()
                fail+=1
                deadline=0
                again=t+(1280 if arm=="fixed" or arm in PRE else
                         min(3072,384*2**min(3,fail-1)))
        if opened and not b.allowed():
            settle(t)
            if not halt:
                while b.cash<64 and review(False): pass
            if halt or not b.allowed():
                s["freeze"]+=1
                continue
        probe=not opened
        if probe:
            s["waiting"]+=1
            s["safe_wait"]+=int(not bad)
            if t<again or not afford(price) or t+LAG>=until: continue
            if not deadline:
                attempt+=1
                score=log(.02/(epoch*(epoch+1)*attempt*(attempt+1)))
                deadline=min(until-1,t+min(290,100+int(11*(-score-4))))
                s["attempts"]+=1
            if t+LAG>deadline: continue
            if score+.085*len(pending)>=0: continue
            # 首份结果回传之前至多两份付费探测，以限制反复失败的浪费。
            if arm not in ("fast","fixed")+PRE and len(pending)>=2 and t-again<=LAG: continue
        view.cash,view.spent=(1. if probe else b.cash),s["used"]/4
        env=DialogWorld(t,seed,risk[t],12)
        out,x=session(env,agent,t,12,probe)
        for k in ("success","wrong","writes","steps","stale","blocked","quit",
                  "amended_ok","double_ok","parse_miss","utterances","repeated"):
            s[k]+=out.get(k,0)
        if x is not None:
            assert probe and not out["writes"]
            s["probe"]+=1
            s["precheck"]+=int(t-again<=LAG)
            s["used"]+=price
            if arm not in ("split","private") and credit and b.cash<120:
                review(True)
            pending.append((t+LAG,t,labels(t,x)))
        if not out["writes"]:
            if not probe: s["incomplete"]+=1
            continue
        assert not probe and b.allowed()
        if tail is not None and not afford(price):
            tail[0]+=1
            tail[1]+=out["wrong"]
            tail[2]+=int(bad)*out["wrong"]
        if bad:
            s["bad_writes"]+=1
            s["bad_errors"]+=out["wrong"]
            s["after"]+=origin
            s["wrong_after"]+=origin*out["wrong"]
        b.write()
        pool.batch.append((t,agent.last[0],out["wrong"]))
        check()
        cap=100000 if arm=="loose" else (48 if arm=="fast" else 92)
        if arm=="target" and (gap.hit or monitor.score>1.5): cap=26
        if arm in POST:
            cap=64 if arm in ("narrow","short") else 92
            if suffix: cap=min(cap,suffix[0])
        if len(pool.batch)>=min(cap,b.chunk(1.)) or not b.allowed(): settle(t)
    settle(n)
    clear()
    s["audit"]=s["fresh2"]+s["hist"]+s["probe"]
    s["waste"]=budget-s["used"]
    s["limited"]=int(not afford(price))
    assert s["used"]==price*s["audit"]-(price-1)*s["pair"]<=budget
    assert s["probe"]==s["expired"]+s["caught"]
    assert s["success"]+s["wrong"]==s["writes"]
    assert s["waiting"]+s["freeze"]+s["incomplete"]+s["writes"]==n
    assert not s["blocked"] and not s["stale"]
    return [s[k] for k in FIELDS+ADDED]


def batch(scenes,arms,seeds,n=24576,quota=512,price=5):
    jobs=[(s,z,n,quota,a,price) for s in scenes for a in arms for z in seeds[s]]
    grouped={}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for job,row in zip(jobs,ex.map(run,jobs),strict=True):
            grouped.setdefault(job[0]+"/"+job[4],[]).append(row)
    return dict(n=n,quota=quota,fields=FIELDS+ADDED,price=price,seeds=seeds,paired=grouped)


if __name__=="__main__":
    emit(batch(SCENES,ARMS[:-len(POST)],{s:list(range(661000+100*i,661008+100*i)) for i,s in enumerate(SCENES)}))
