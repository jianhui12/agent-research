"""逐客户闭环实验。环境控制故障和污染，证书与解锁器不读取这些状态。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import expm1
from random import Random
import json

from .panel_agent import Agent
from .panel_risk import WARM
from .renew_run import Window, session, Archive
from .renew_world import RenewWorld
from .renew_bound import limit
from .relay_bank import Proxy
from .relay_gate import Unlock
from .relay_world import RelayWorld
from .relay_stop import Stop


SCENES = ("clean", "mild", "varied", "cluster", "long", "archive", "permanent",
          "silent", "collapse", "frequent", "late", "quiet", "relapse", "surprise", "pulses")
ARMS = ("v90", "streak", "flat", "fast", "pace", "fixed", "plain", "dense", "joint",
        "static", "trust", "frozen", "early", "bridge", "save", "wait", "short", "lean", "wide", "target", "matched", "single", "loose", "monitor", "trip", "sentinel", "priced", "zero", "mixed")
FIELDS = ("success","writes","wrong","used","probes","old","old_rounds","restored",
          "opens","early","unsafe","bad_writes","bad_errors","safe_ok","after_ok",
          "violate","warm","over","miss","channel","amended_ok","double_ok","stale",
          "blocked","quit","freeze","waiting","longest","wasted","n","epochs","starts",
          "steps","missed","false_alarm","audit_pos","closed_good","safe_n","unsafe_n")


def profile(name, seed, n):
    if name not in SCENES:
        raise ValueError(name)
    rng = Random(f"relay94/clock/{seed}")
    cycles = 5 if name == "frequent" else 2 if name in ("mild","clean","archive","long","quiet") else 3
    if name in ("relapse","surprise","pulses"):
        cycles = 0
    if name == "late":
        cycles = 1
    periods = []
    for k in range(cycles+1):
        start, end = n*k//(cycles+1), n*(k+1)//(cycles+1)
        span = end-start
        relapsed = end
        p = rng.choice((.105,.145,.22,.34))
        delay = rng.randint(span//12, 2*span//5)
        if k == 0 or name in ("clean","quiet"):
            delay = 0
        elif name == "mild":
            p = .105
        elif name == "archive":
            p = .3125
        elif name in ("long","late"):
            delay = rng.randint(span//3, 3*span//5)
        elif name == "permanent":
            delay = span
        elif name == "silent":
            delay = 0
            relapsed = start+span//3
        elif name == "collapse":
            p, delay = .34, span
        periods.append((start,end,start+delay,p,relapsed))
    return periods


class Source:
    """机会到来前独立生成错误带。历史受损的不可见部分只在评分层统计。"""
    def __init__(self, name, seed, n):
        self.name = name
        self.random = Random(f"relay94/evidence/{seed}").randbytes(4*n)
        self.hidden = self.true = 0

    def answer(self, i, wrong, probe):
        if self.name == "collapse":
            return False
        v = int.from_bytes(self.random[i*4:i*4+4], "big")/4294967296
        if self.name == "cluster" and not probe and wrong:
            self.true += 1
            if self.hidden+1 <= .25*self.true+6:
                self.hidden += 1
                return False
            return True
        if self.name == "quiet":
            return bool(wrong)
        if wrong:
            # 真错时保留检出率不低于 .75（探测）与 .85（存档）。
            return v < ((.75 if probe else .85) if (i//863)%2 == 0 else .96)
        return v < .0039


def opening(reg, now, fixed, relapse, incidents):
    """只用于评分。reg 与 now 属于同一个公开版本，区间左闭右开。"""
    if now < fixed or reg >= relapse:
        return "continuous"
    if now >= relapse:
        return "new"
    for lo, hi, _ in incidents:
        if lo <= now < hi:
            return "continuous" if reg >= lo else "new"
    return "clear"


def run_one(arg, scoring=None):
    name, seed, n, quota, arm = arg
    if arm not in ARMS:
        raise ValueError(arm)
    clock = profile(name,seed,n)
    audit = Archive(seed+10000000)
    source = Source(name,seed,n)
    policy = Agent("cautious", n, quota)
    view = policy.ledger = Window(quota)
    bank = Proxy(1.,0.) if arm == "trust" else Proxy()
    if arm in ("lean","target"):
        bank = Proxy(slope=.0108)
    if arm in ("priced","zero","mixed","sentinel"):
        from .relay_price import Budget
        bank = Budget(exact=arm!="zero")
    s = Counter(n=n, epochs=len(clock)-1)
    j, wait, gate, gap, reports = 0, None, None, 0, 0
    start, end, fixed, severity, relapse = clock[0]
    monitor = Stop(arm=="trip") if arm in ("monitor","trip","sentinel") else None
    reset, generation, reg = False, 0, 0
    incidents = []
    if name in ("relapse","surprise","pulses"):
        # 未通知的故障，与可见的审批版本完全分离。
        rng = Random(f"relay97/incident/{seed}")
        count = 3 if name=="pulses" else 2
        for k in range(count):
            block = n//count
            a = block*k + rng.randint(block//5,block*2//5)
            b = a+rng.randint(block//6,block//3)
            incidents.append((a,b,.105 if name=="surprise" else rng.choice((.15,.24,.32))))
    gate_arm = arm if arm in ("v90","streak","flat","fast","fixed","dense","plain","pace","bridge","save","wait","short","lean","wide","target","matched","single","loose") else "joint"
    if arm in ("priced","zero","mixed","sentinel"):
        gate_arm = "matched" if arm=="mixed" else "loose"
    if monitor and arm != "sentinel":
        gate_arm = "wide"
    delay = 8
    old_try, history_gate = 0, 0

    def check():
        if .75*s["wrong"] > reports+6:
            s["channel"] = 1
        if s["wrong"] > bank.upper+1e-7:
            s["miss"] = 1
        if s["wrong"] > limit(s["writes"])+1e-7:
            s["violate"] = 1
        if s["writes"] >= WARM:
            s["warm"] = 1
            if s["wrong"] > .1*s["writes"]:
                s["over"] = 1

    def receive(tick):
        nonlocal reset
        event = audit.due(tick)
        if event is None:
            return
        _, plan, sample = event
        hits = sum(x[2] for x in sample)
        s["audit_pos"] += hits
        bank.settle(plan,hits)
        if plan.refresh:
            if bank.allowed():
                s["restored"] += 1
        else:
            for i,g,y in sample:
                if monitor and (gate is None or gate.open) and monitor.feed(i,y):
                    reset = True
                policy.trust.observe(tick,i,plan.k/plan.m,g,"bad" if y else "clean")
        check()

    def close(tick):
        m = bank.n-bank.closed
        k = 1 if arm in ("priced","mixed","sentinel") else int(m*(-expm1(-bank.lam)))+1
        if s["used"]+k > quota:
            bank.settle(bank.batch(0),0)
            check()
        else:
            audit.draw(tick, delay, bank.batch(k))
            s["used"] += k

    def size():
        if arm not in ("lean", "target"):
            return bank.size(quota-s["used"],arm!="static")
        den = -expm1(-bank.lam)
        # 现金较低时适当牺牲名额，充足时接近单抽最大可行批量。
        return max(8, int(min(.935,max(.46,-expm1(-bank.cash*bank.lam*bank.s)))/den))

    def due():
        return (not bank.pending and bank.n > bank.closed and
                (not bank.allowed() or bank.n-bank.closed >= size()))

    for i in range(n):
        receive(i)
        if i == end or reset:
            assert wait is None
            if i == end:
                j += 1
                start,end,fixed,severity,relapse = clock[j]
            else:
                s["epochs"] += 1
            reset = False
            generation += 1
            reg = i
            gate = Unlock(gate_arm,generation,quota)
            if arm=="target":
                gate.e = gate.alpha = .02/(len(clock)-1)
            if arm=="early":
                gate.open=True
                s["opens"] += 1
                if i < fixed:
                    s["early"] += 1
            if not bank.pending and bank.n>bank.closed:
                close(i)
        if wait is not None and wait[0] == i:
            _, label, slots = wait
            wait = None
            gate.observe(i,label,slots)
            if gate.open:
                if monitor:
                    monitor.clear(i)
                s["opens"] += 1
                kind = opening(reg, i, fixed, relapse, incidents)
                if scoring is not None:
                    scoring[kind] += 1
                if kind == "continuous":
                    s["early"] += 1
        danger = i < fixed or i >= relapse
        if name in ("relapse","surprise","pulses"):
            danger = False
            for lo,hi,strength in incidents:
                if lo <= i < hi:
                    severity, danger = strength, True
                    break
        s["unsafe_n" if danger else "safe_n"] += 1
        gap += 1
        if due():
            close(i)
        if not bank.allowed():
            s["freeze"] += 1
            if (not bank.pending and bank.n == bank.closed and old_try < 8 and
                i >= history_gate and arm != "frozen" and s["used"] < quota):
                offer = bank.target(48)
                if offer and offer[0]+s["used"] <= quota:
                    k,eta = offer
                    audit.draw(i,delay,bank.renew(k,eta))
                    s["used"] += k
                    s["old"] += k
                    s["old_rounds"] += 1
                    old_try += 1
                    history_gate = i+24
                else:
                    history_gate = n
            s["steps"] += 1
            continue
        probe = gate is not None and not gate.open
        if probe:
            s["waiting"] += 1
            if not danger:
                s["closed_good"] += 1
            if wait or not gate.time(i,quota-s["used"],end,delay):
                s["steps"] += 1
                continue
        view.cash, view.spent = bank.cash,s["used"]
        env = (RenewWorld(i+n, seed, "tail" if danger else "normal", 12) if name=="archive"
               else RelayWorld(i,seed,severity if danger else 0.,12))
        out, shadow = session(env,policy,i,12,probe)
        for key in ("success","writes","wrong","steps","stale","blocked","quit","amended_ok","double_ok"):
            s[key] += out[key]
        if shadow is not None:
            slots = min(quota-s["used"],(end-1-i)//delay)
            assert probe and not out["writes"] and wait is None and slots >= 1
            label = source.answer(i,shadow,True)
            wait = i+delay,label,slots
            if not gate.used:
                s["starts"] += 1
            s["used"] += 1
            s["probes"] += 1
        if not out["writes"]:
            continue
        assert not probe and bank.allowed()
        if danger:
            s["unsafe"] = 1
            s["bad_writes"] += 1
            s["bad_errors"] += out["wrong"]
        else:
            s["safe_ok"] += out["success"]
        if j:
            s["after_ok"] += out["success"]
        if out["success"]:
            s["longest"] = max(s["longest"],gap-1)
            gap = 0
        bank.write()
        y = source.answer(i,out["wrong"],False)
        reports += y
        s["missed"] += int(out["wrong"] and not y)
        s["false_alarm"] += int(not out["wrong"] and y)
        audit.rows.append((i,policy.last[0],y))
        check()
        if due():
            close(i)
    assert wait is None
    receive(n+delay)
    if bank.n>bank.closed:
        close(n+delay)
        receive(n+delay*2)
    s["longest"] = max(s["longest"],gap)
    s["wasted"] = quota-s["used"]
    assert not bank.pending and not audit.event
    assert s["used"] == bank.known+s["probes"] <= quota
    assert s["writes"] == bank.n == s["success"]+s["wrong"]
    assert not s["stale"] and not s["blocked"] and s["steps"] <= 12*n
    assert s["safe_n"]+s["unsafe_n"] == n and s["early"] <= s["opens"] <= s["epochs"]
    return [s[k] for k in FIELDS]


def run(scenes, arms, start, reps, n=24576, quota=384):
    seeds = {name:list(range(start+100*i, start+100*i+reps)) for i,name in enumerate(scenes)}
    jobs = [(name,seed,n,quota,arm) for name in scenes for seed in seeds[name] for arm in arms]
    pairs = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for job,row in zip(jobs, ex.map(run_one,jobs)):
            pairs.setdefault(job[0]+"/"+job[-1],[]).append(row)
    return dict(n=n, quota=quota, seeds=seeds, fields=FIELDS, paired=pairs)


def emit(d):
    print(json.dumps(d,sort_keys=True,separators=(",",":")))


if __name__ == "__main__":
    emit(run(["clean","mild","varied","long","permanent","archive"],
             ["v90","streak","flat","fast","pace","fixed","plain","joint","static"], 394100, 3))
