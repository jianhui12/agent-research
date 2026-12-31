"""逐客户授权闭环。环境、取证渠道、历史证书和当前检验分离。"""
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from math import expm1
from random import Random

from .panel_agent import Agent
from .panel_risk import WARM
from .renew_bound import limit
from .renew_run import Window,session
from .relay_world import RelayWorld
from .relay_run import emit
from .relay_gate import Unlock
from .relay_stop import Stop
from .tide_dialog import DialogWorld
from .tide_risk import Ledger,Calibrate,reviews
from .tide_fresh import Ticket
from .tide_plan import charge,window,possible
from .tide_mix import Mix,design

ECO=("mix","flow","discount","once")

PLANS=("plan","delay","gain","spare","separate","nodrift","pause","later","longer","noextra","equal","solo","slowraw")+ECO

SCENES=("clear","archive","recur","rise","switch","thin","burst","blind","hide","persistent","shift")
ARMS=("serial","parallel","raw","timed","apart","flat","simple","small","lean","reserve","rescue","control")+PLANS
FIELDS=("success","wrong","writes","n","steps","stale","blocked","quit","amended_ok",
        "double_ok","parse_miss","utterances","repeated","used","anchors","probes","pairs",
        "old","fresh","waste","obsolete","attempts","timeout","opens","dangerous","continuous",
        "new","alarms","freeze","waiting","bad_n","bad_writes","bad_errors","safe_ok","longest",
        "miss","violate","warm","over","floor_fail","lower_ppm","old_wrong","n0","halt",
        "late","early_age","maxage","safe_reject","starts","known_k","known_n","gate_age")
LAG=8


def schedule(scene,seed,n):
    """返回公开切点和隐含错配风险。只有评分和情景生成层读取风险。"""
    if scene not in SCENES or n<3000: raise ValueError("scene")
    rng=Random(f"tide103/hazard/{seed}")
    risk=[0.]*n
    # 每次接管须暂停，recur 两次复发无公开标记。
    count=3 if scene in ("recur","switch","thin","persistent") else 2
    cuts=[n*k//count for k in range(count+1)]
    for j,(lo,hi) in enumerate(zip(cuts,cuts[1:])):
        if scene in ("clear","archive"): continue
        if scene=="recur":
            if j==0: continue
            lo+=rng.randint(600,1100)
        if scene in ("burst","rise"):
            lo+=rng.randint(24,102)
        p=rng.choice((.14,.20,.28))
        width=rng.randint(800,1600)
        if scene=="shift":
            width=rng.choice((0,rng.randint(200,4000),rng.randint(1800,5200)))
            p=rng.choice((.105,.16,.26))
        if scene=="persistent": width=hi-lo
        if scene=="rise": width+=1600
        if scene=="burst": p=.34
        if scene=="hide": p=.32
        for i in range(lo,min(hi,lo+width)):
            risk[i]=min(p,.00016*(i-lo)) if scene in ("rise","recur") else p
    return ([0,n] if scene=="recur" else cuts),risk


class Channel:
    def __init__(self,scene,seed,n):
        self.name=scene
        self.s=Random(f"tide103/quality/{seed}").choice((.84,.91,.97))
        if scene=="thin": self.s=.64
        self.cal=Random(f"tide103/controls/{seed}")
        self.live=Random(f"tide103/live/{seed}").randbytes(8*n)
        self.old=Random(f"tide103/old/{seed}").randbytes(4*(n+8192))

    def control(self):
        return self.cal.random()<self.s

    def archive(self,t,wrong):
        u=int.from_bytes(self.old[4*(t+8192):4*(t+8192)+4],"big")/2**32
        return u < (self.s if wrong else .003)

    def pair(self,t,wrong):
        s=self.s
        if self.name=="shift":
            s=(.92,.9,.54,.86)[(t//479)%4]
        if self.name in ("switch","thin","rise"):
            s=(.94,.47,.83,.63)[(t//237)%4]
        if self.name=="blind": s=0.
        live=0. if self.name=="hide" else s
        u=int.from_bytes(self.live[t*8:t*8+4],"big")/2**32
        v=int.from_bytes(self.live[t*8+4:t*8+8],"big")/2**32
        return u<(live if wrong else .003),v<s


class Pool:
    """预存一份外源报告。未被抽中的内容绝不进入数据依赖的决策。"""
    def __init__(self,seed):
        self.rng=Random(f"tide103/draw/{seed}")
        self.free=[]
        self.batch=[]

    def pick(self,old):
        if old:
            i=self.rng.randrange(len(self.free))
            self.free[i],self.free[-1]=self.free[-1],self.free[i]
            return self.free.pop()
        z=self.batch.pop(self.rng.randrange(len(self.batch)))
        self.free.extend(self.batch)
        self.batch=[]
        return z


def run_one(args,environment=None):
    scene,seed,n,quota,arm,world=args
    if arm not in ARMS or world not in ("dialog","relay") or quota<64:
        raise ValueError("design")
    cls=DialogWorld if world=="dialog" else RelayWorld
    if environment is None:
        cuts,risk=schedule(scene,seed,n)
        channel=Channel(scene,seed,n)
    else:
        cuts,risk,channel=environment(scene,seed,n)
    pool=Pool(seed)
    budget=4*quota
    s=Counter(n=n)
    b=Ledger()
    cal=Calibrate()
    agent=Agent("cautious",n,quota)
    view=agent.ledger=Window(quota)
    detector=Stop()
    serial=arm in ("serial","parallel")
    planned=arm in PLANS
    coin=Random(f"tide108/toss/{seed}")
    mix=arm in ("mix","discount","once")
    live_controls=0
    independent=arm in ("apart","control","separate","solo","once")
    optim=planned and arm not in ("delay","equal")
    wait_time=(1640 if arm!="later" else 2750) if planned and arm not in ("gain","spare") else 0
    quota_initial=32 if arm=="small" else 48
    def anchor():
        y=channel.control()
        cal.add(y)
        s["used"]+=4
        s["anchors"]+=1
        if cal.s>channel.s: s["floor_fail"]=1

    for _ in range(quota_initial): anchor()
    if scene not in ("clear","recur"):
        # 初始交接历史无先验报告。指数从零起，由旧单逐次提供信息。
        r=Random(f"tide103/history/{seed}")
        b.n=b.closed=s["n0"]=8192
        b.upper=8192.
        b.lam=0.
        for i in range(-8192,0):
            wrong=r.random()<.006
            s["old_wrong"]+=int(wrong)
            pool.free.append((i,None,channel.archive(i,wrong)))

    def check():
        count=s["old_wrong"]+s["wrong"]
        if count>b.upper+1e-7: s["miss"]=1
        if count>limit(b.n): s["violate"]=1
        if b.n>=WARM:
            s["warm"]=1
            if count>.10*b.n: s["over"]=1

    def review(cost=4):
        if (b.closed!=b.n or not pool.free or s["used"]+cost>budget or cal.s<=0):
            return False
        d=charge(b.n,b.seen,cal.s) if optim else .9
        if not d: return False
        receipt=b.review(cal.s,d)
        _,_,y=pool.pick(True)
        b.settle(receipt,y)
        s["old"]+=1
        s["used"]+=cost
        if cost==1: s["pairs"]+=1
        check()
        return True

    def close(t):
        nonlocal alarm
        m=b.n-b.closed
        if not m: return
        assert m==len(pool.batch)
        if s["used"]+4>budget or m*(-expm1(-b.lam))>=cal.s:
            b.skip()
            pool.free.extend(pool.batch)
            pool.batch=[]
        else:
            receipt=b.batch(cal.s)
            idx,g,y=pool.pick(False)
            b.settle(receipt,y)
            s["fresh"]+=1
            s["used"]+=4
            if detector.feed(idx,y): alarm=True
            agent.trust.observe(t,idx,1/m,g,"bad" if y else "clean")
            if s["fresh"]%12==0 and s["used"]+4<=budget: anchor()
        check()
    waiting=deque()
    block=0
    epoch=attempt=0
    opened=False
    alarm=False
    gate=None
    begin=reg=next_time=0
    until=cuts[1]
    gap=0
    cap=0
    paired_cost=1
    goal=210 if arm=="reserve" else 96 if arm=="lean" else 148
    if arm=="noextra": goal=0
    # 报警重开或换版。只有公开时点、监测器和到期规则能改变控制状态。
    for t in range(n):
        if t==0 or t==until or alarm:
            close(t)
            alarm=False
            if t==until:
                block+=1
                until=cuts[block+1]
            epoch+=1
            attempt=0
            opened=False
            gate=None
            s["obsolete"]+=len(waiting)
            waiting.clear()
            reg=t
            lag=wait_time
            if arm in ("flow","mix","once") and not b.n:
                lag=0
            next_time=t+min(lag,(until-1-t)//3)
            cap=64
            detector.clear(t)
        bad=risk[t]>=.1
        s["bad_n"]+=int(bad)
        gap+=1
        if not opened:
            if gate is not None and not serial and t>gate.end:
                s["timeout"]+=1
                gate=None
                s["obsolete"]+=len(waiting)
                waiting.clear()
                next_time=t+160
            if gate is None and t>=next_time and cal.s>.10 and (not planned or budget-s["used"]>=5):
                begin=t
                attempt+=1
                if serial:
                    gate=Unlock("wide",epoch,budget,sensitivity=cal.s)
                else:
                    mode={"raw":"raw","flat":"constant","simple":"fixed"}.get(arm,"timed")
                    if arm in ("nodrift","slowraw"): mode="raw"
                    length=window(epoch,attempt) if planned and arm not in ("delay","longer","gain") else 296
                    gate=(Mix if mix else Ticket)(epoch,attempt,t,horizon=length,mode=mode,known=cal.s)
                    if planned and mode!="raw" and not possible(t,gate.end,[],gate.log_e,(budget-s["used"])//5):
                        gate=None
                        next_time=n
                s["attempts"]+=1
            if waiting and waiting[0][0]==t:
                _,stamp,y,c=waiting.popleft()
                s["late"]+=1
                if serial:
                    room=(budget-s["used"])//4+1+len(waiting)
                    slots=1+(until-1-t)//(LAG if arm=="serial" else 1)
                    gate.observe(t,y,min(room,slots))
                    next_time=gate.next
                    if not gate.open and gate.e<=0:
                        s["obsolete"]+=len(waiting)
                        waiting.clear()
                        next_time=n
                else:
                    gate.add(t,stamp,y,c)
                if gate.open:
                    # 同一时刻补齐尚欠历史，无法满足时不把统计通过计作真实重启。
                    while not b.allowed() and review(): pass
                    if optim and arm!="noextra":
                        for _ in range(36):
                            if b.cash>=goal or s["used"]+24>budget or not review(): break
                    s["obsolete"]+=len(waiting)
                    waiting.clear()
                    if b.allowed():
                        opened=True
                        s["opens"]+=1
                        s["gate_age"]+=t-begin
                        s["maxage"]=max(s["maxage"],t-begin)
                        if bad:
                            s["dangerous"]+=1
                            s["early_age"]+=t-begin
                            s["continuous" if min(risk[reg:t+1])>=.1 else "new"]+=1
                        detector.clear(t)
                    else:
                        gate=None
                        next_time=n
                elif y and not serial and gate.log_e < -4.5:
                    # 观察到不利反馈时丢弃待返回队列。不同尝试不共用同一付费证据。
                    gate=None
                    s["obsolete"]+=len(waiting)
                    waiting.clear()
                    next_time=t+(810 if arm not in ("rescue","pause","solo","slowraw")+ECO else 1280)
        if opened and not b.allowed():
            close(t)
            if alarm:
                s["freeze"]+=1
                s["steps"]+=1
                continue
            if not b.allowed():
                offer=reviews(b,cal.s,48,(budget-s["used"])//4)
                if offer:
                    for _ in range(offer): review()
                if not b.allowed():
                    s["freeze"]+=1
                    s["steps"]+=1
                    continue
        probe=not opened
        if probe:
            s["waiting"]+=1
            s["safe_reject"]+=int(not bad)
            fee=4 if serial or arm=="flat" else 5
            if (gate is None or next_time>t or t+LAG>=until or
                (serial and (budget-s["used"])//4+len(waiting)<gate.need()) or
                (arm=="serial" and waiting) or s["used"]+fee>budget
                or (not serial and t+LAG>gate.end)):
                s["steps"]+=1
                continue
            if arm in ("mix","flow","once") and waiting and gate.log_e+.068*len(waiting)>=0:
                s["steps"]+=1
                continue
        # 只在副本上需要一次试执行，真实账本的现金不能冻结无写入的探测。
        assert probe or b.allowed()
        view.cash,view.spent=(1. if probe else b.cash),s["used"]/4
        env=cls(t,seed,risk[t],12)
        out,x=session(env,agent,t,12,probe)
        for key in ("success","wrong","writes","steps","stale","blocked","quit",
                    "amended_ok","double_ok","parse_miss","utterances","repeated"):
            s[key]+=out.get(key,0)
        if x is not None:
            assert probe and not out["writes"]
            include=not (serial or arm=="flat")
            if mix:
                include=coin.random()<design(gate.end-t)[1]
                fee=4+int(include)
            live_controls+=int(include)
            s["used"]+=fee
            s["probes"]+=1
            # 先定旧单回查及其价格，之后才打开当前反馈。
            if cap and b.n and b.cash<goal and s["used"]+(4 if independent else paired_cost)<=budget:
                if review(4 if independent else paired_cost):
                    cap-=1
            y,c=channel.pair(t,x)
            waiting.append((t+LAG,t,y,c if include else None))
        if not out["writes"]:
            continue
        assert not probe
        if bad:
            s["bad_writes"]+=1
            s["bad_errors"]+=out["wrong"]
        else:
            s["safe_ok"]+=out["success"]
        if out["success"]:
            s["longest"]=max(s["longest"],gap-1)
            gap=0
        b.write()
        pool.batch.append((t,agent.last[0],channel.archive(t,out["wrong"])))
        check()
        if len(pool.batch)>=b.chunk(cal.s) or not b.allowed():
            close(t)
            s["alarms"]+=int(alarm)

    close(n)
    s.update(waste=budget-s["used"],lower_ppm=int(cal.s*1e6),
             known_n=cal.n,known_k=cal.k,starts=epoch,halt=int(not opened))
    s["longest"]=max(s["longest"],gap)
    assert not waiting and s["obsolete"]+s["late"]==s["probes"]
    assert s["used"]==4*(s["anchors"]+s["fresh"]+s["old"]+s["probes"])-3*s["pairs"]+live_controls
    assert s["used"]<=budget and b.n==s["n0"]+s["writes"]
    assert len(pool.free)+b.seen==b.n and b.seen==s["fresh"]+s["old"]
    assert s["success"]+s["wrong"]==s["writes"] and s["steps"]<=12*n
    assert not s["blocked"] and not s["stale"]
    return [s[k] for k in FIELDS]


def experiment(scenes,arms,start,reps,n=24576,quota=512,world="relay"):
    seeds={s:list(range(start+100*i,start+100*i+reps)) for i,s in enumerate(scenes)}
    jobs=[(s,z,n,quota,a,world) for s in scenes for z in seeds[s] for a in arms]
    paired={}
    with ProcessPoolExecutor(max_workers=16) as ex:
        for job,row in zip(jobs,ex.map(run_one,jobs),strict=True):
            paired.setdefault(job[0]+"/"+job[4],[]).append(row)
    return dict(n=n,quota=quota,world=world,paired=paired,fields=FIELDS,seeds=seeds)


if __name__=="__main__":
    emit(experiment(("clear","archive","recur","rise","switch","thin","burst","blind"),
                    ("serial","parallel","timed","apart","flat","raw","simple","small","reserve","rescue"),
                    510300,4,n=16384,quota=384))
