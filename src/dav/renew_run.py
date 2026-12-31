"""闭环实验。控制器不读取评分器，外源模拟器仅在付费抽签且到期后交付历史事实。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from math import expm1, floor, log
from random import Random
import json

from .panel_agent import Agent
from .panel_risk import WARM, RATE
from .panel_run import stream
from .renew_bound import Certificate, limit
from .renew_world import RenewWorld
from .renew_watch import SCENES as WATCH, TRANSFER, Watch, repaired
from .renew_tail import Filter, fresh_target


MODERN = ('risk', 'filter', 'safe', 'exact', 'defer', 'mute', 'restart', 'branch', 'linear', 'split', 'frozen', 'rebuild', 'streak', 'watch', 'cautious_reset')


def factory(name, n):
    if name in ("handoff", "partial"):
        stride = 1 if name == "handoff" else 3
        return (lambda i, seed, mode, budget: RenewWorld(i+n, seed, mode, budget),
                lambda i: "tail" if i < 4096 and i % stride == 0 else "normal")
    if name in ("normal", "recovery", "tail"):
        return RenewWorld, lambda i: name
    return stream("ordinary" if name == "cold" else name, n)


class Archive:
    """只在实验层保存交易真值。收费样本与策略分离，按写入编号索引。"""
    def __init__(self, seed):
        self.rng = Random(f"DAV81/external/{seed}")
        self.rows = []
        self.seen = set()
        self.event = None

    def draw(self, tick, lag, plan, attack=False):
        ids = ([i for i in range(len(self.rows)) if i not in self.seen] if plan.refresh
               else range(len(self.rows)-plan.m, len(self.rows)))
        if len(ids) != plan.m or self.event is not None:
            raise RuntimeError("sample frame")
        chosen = self.rng.sample(ids, plan.k)
        self.seen.update(chosen)
        sample = [self.rows[i] for i in chosen]
        # 定向违约试验。外部裁定本身在有错时被替换成 clean。
        if attack:
            sample = [(t, g, False) for t, g, bad in sample]
        self.event = tick+lag, plan, sample

    def due(self, tick):
        if self.event and tick >= self.event[0]:
            event, self.event = self.event, None
            return event


class Tail:
    """用近期抽中错误的单侧累积和触发隔离，恢复用单独付费的模拟订单。"""
    def __init__(self):
        self.score = self.next = self.clean = self.alarms = 0
        self.locked = False

    def update(self, tick, hit):
        self.score = max(0., self.score+(log(.30/.02) if hit else log(.70/.98)))
        if not self.locked and self.score >= 3.45:
            self.locked = True
            self.clean = 0
            self.next = tick+24
            self.alarms += 1

    def probe(self, tick, hit):
        self.clean = 0 if hit else self.clean+1
        self.next = tick+56
        if self.clean >= 8:
            self.locked = False
            self.score = 0.


class Window:
    """复用 v79 对话、审计与重签逻辑。真实风险检查和抽签交给批次账本。"""
    mode = "batch"
    spent = 0

    def __init__(self, quota):
        self.quota = quota
        self.cash = 0.

    def quote(self, request, q):
        return True


def session(env, agent, tick, budget, probe=False):
    gen = agent.decide(tick, budget)
    action = next(gen)
    checked = None
    shadow = None
    while True:
        if action == "T":
            checked = None
        if action == "P":
            checked = env.view()["values"][:6]
        if action == "W":
            obs = env.view()
            assert obs["ticket"] and checked == obs["values"][:6] and obs["left"] >= 2
            if probe:
                isolated = copy(env)
                assert isolated.step("W") == "written"
                assert isolated.step("R") == "receipt"
                shadow = isolated.metrics()["wrong"]
                action = "S"
        ans = env.step(action)
        if ans in ("quit", "blocked", "receipt", "stop"):
            break
        action = gen.send(ans)
    return env.metrics(), shadow


def make_bank(arm):
    if arm in ("linear", "split", "frozen"):
        from .renew_match import Linear, Split
        return Split() if arm == "split" else Linear()
    if arm in ("restart", "rebuild"):
        from .renew_reset import Restart
        return Restart()
    if arm == "branch":
        from .renew_branch import Branch
        return Branch()
    if arm in ("spend", "exact"):
        from .renew_spend import Spending
        return Spending()
    return Certificate()


def cohort(n, i, left, bank, arm, detector):
    if arm in MODERN:
        return fresh_target(n, i, left, bank, detector)
    max_size = max(1, int(.66/(-expm1(-bank.lam))))
    return min(max_size, max(8, round(.81*(n-i)/max(1, left))))


def run_one(args):
    name, seed, n, quota, arm = args
    if arm == "trim":
        arm, quota = "risk", 3*quota//4
    if arm not in ("legacy", "common", "tight", "gate", "base", "retro", "tail", "full", "spend", "broken")+MODERN:
        raise ValueError(arm)
    if name in WATCH:
        repair_at = repaired(name, seed, n)
        make, law = factory("handoff", n)
        law = lambda i: "tail" if i < repair_at else "normal"
    else:
        make, law = factory(name, n)
    original = arm in ("legacy", "common", "tight", "gate")
    recover = arm in ("retro", "full", "spend", "broken", "risk", "filter", "exact", "defer", "mute", "restart", "branch", "linear", "split", "rebuild", "streak", "watch", "cautious_reset")
    isolate = arm in ("tail", "full", "spend", "broken") + MODERN
    start = 1024 if name == "cold" else 0
    budget, delay = 12, 8
    agent, detector, archive = Agent("cautious", n, quota), Tail(), Archive(seed)
    if arm in ("tight", "gate"):
        from .renew_tight import Tight
        agent.ledger = Tight(quota)
    if arm == "gate" or arm in MODERN:
        detector = Filter(arm != "filter")
    coin = Random(f"DAV81/legacy/{seed}")
    bank = make_bank({"streak":"split", "watch":"split", "cautious_reset":"rebuild"}.get(arm, arm))
    if not original:
        agent.ledger = Window(quota)
    ledger = agent.ledger
    s = Counter()
    used = 0
    arrivals = [[] for _ in range(256)] if original else None
    corrupt = arm in ("broken", "mute")
    pause_start = first_restart = None
    review_attempts = 0
    gate = TRANSFER if name in ("handoff", "partial")+WATCH else 0
    transfer = gate
    shadow = None
    longest = gap = 0

    def check():
        bound = ledger.bound if original else bank.upper
        w = s["writes"]
        if s["wrong"] > bound+1e-6:
            s["miss"] = 1
        if s["wrong"] > limit(w)+1e-6:
            s["violate"] = 1
        if w >= WARM:
            s["warm"] = 1
            if s["wrong"] > .1*w:
                s["over"] = 1

    def receive(t):
        nonlocal first_restart, shadow
        if original:
            if shadow and shadow[0] <= t:
                detector.probe(t, shadow[1])
                shadow = None
            slot = arrivals[t % 256]
            for i, p, g, label in slot:
                ledger.settle(i, label)
                if arm == "gate":
                    detector.update(t, int(label != "clean"))
                agent.trust.observe(t, i, p, g, label)
                check()
            slot.clear()
            return
        if shadow and shadow[0] <= t:
            detector.probe(t, shadow[1])
            shadow = None
        event = archive.due(t)
        if not event:
            return
        now, plan, sample = event
        hits = sum(row[2] for row in sample)
        bank.settle(plan, hits)
        if plan.refresh:
            s["old_hits"] += hits
            if bank.allowed():
                s["released"] += 1
                if first_restart is None:
                    first_restart = now
        else:
            for i, g, y in sample:
                agent.trust.observe(now, i, plan.k/plan.m, g, "bad" if y else "clean")
                if isolate and i >= transfer:
                    detector.update(now, y)
        check()

    def close(t):
        nonlocal used
        size = bank.n-bank.closed
        if arm == "defer" and t < start:
            return
        k = int(size*(-expm1(-bank.lam)))+1
        if t < start or used+k > quota:
            bank.settle(bank.batch(0), 0)
            check()
        else:
            archive.draw(t, delay, bank.batch(k), corrupt)
            used += k
            s["batches"] += 1

    for i in range(n):
        receive(i)
        if i == transfer:
            if name in WATCH and arm in ("watch", "streak", "cautious_reset"):
                detector = Watch(quota, streak=arm == "streak")
            if name in WATCH or arm in ("linear", "split", "frozen", "rebuild"):
                from .renew_match import digest
                s["signature"] = digest(archive)
            s["pre_n"] = bank.n
            s["pre_bad"] = s["wrong"]
        trial = False
        stopped = False
        if not original:
            if not bank.pending and bank.n > bank.closed and (
                    not bank.allowed() or bank.n-bank.closed >= cohort(n, i, quota-used, bank, arm, detector)):
                close(i)
            if not bank.allowed():
                stopped = True
                s["freeze"] += 1
                if not bank.pending and bank.n == bank.closed:
                    if pause_start is None:
                        pause_start = i
                    if recover and i >= max(start, gate) and review_attempts < 8 and used < quota:
                        design = bank.target(64 if arm in MODERN else 120)
                        if design and used+design[0] <= quota:
                            k, eta = design
                            archive.draw(i, delay, bank.renew(k, eta), corrupt)
                            s["renewals"] += 1
                            s["old"] += k
                            used += k
                            review_attempts += 1
                            gate = i+24
                        else:
                            gate = n
            elif isolate and detector.locked:
                s["hold"] += 1
                if shadow is None and i >= detector.next and used < quota and i >= start:
                    trial = True
                else:
                    stopped = True
            ledger.cash = max(1., bank.cash)
            ledger.spent = used
        elif arm == "gate" and detector.locked:
            s["hold"] += 1
            if shadow is None and i >= detector.next and used < quota:
                trial = True
            else:
                stopped = True
        gap += 1
        if stopped:
            # 未询问也未写入的到访者，等价于一步 S。
            s["steps"] += 1
            continue
        env = make(i, seed, law(i), budget)
        if original and i < start:
            ledger.quota = 0
        elif original:
            ledger.quota = quota-s["probes"]
        out, label = session(env, agent, i, budget, trial)
        for key in ("success", "writes", "wrong", "steps", "checks", "quit", "blocked",
                    "stale", "double", "double_ok", "panels", "waits", "amended_ok"):
            s[key] += out[key]
        if label is not None:
            assert trial and not out["writes"]
            shadow = i+delay, 0 if corrupt else label
            used += 1
            s["probes"] += 1
        if not out["writes"]:
            continue
        if out["success"]:
            longest = max(longest, gap-1)
            gap = 0
        g, quote, _, _ = agent.last
        s["ok"+str(i*3//n)] += out["success"]
        s["err"+str(i*3//n)] += out["wrong"]
        if i >= transfer:
            s["postopp"] += out["success"]
            if name in WATCH:
                if i < repair_at:
                    s["premature"] = 1
                    s["early_writes"] += 1
                    s["early_bad"] += out["wrong"]
                else:
                    s["late_ok"] += out["success"]
        if first_restart is not None and i >= first_restart:
            s["after"] += out["success"]
            s["resume"] = 1
        if original:
            if ledger.post(i, quote, coin.random()):
                lag, val = (env.reference() if arm == "common" else
                            (delay, "bad" if out["wrong"] else "clean"))
                assert lag < 256
                arrivals[(i+lag) % 256].append((i, quote.p, g, val))
                used += 1
        else:
            bank.write()
            archive.rows.append((i, g, out["wrong"]))
            if not bank.pending and bank.n-bank.closed >= cohort(n, i, quota-used, bank, arm, detector):
                close(i)
        check()
    if original:
        for i in range(n, n+256):
            receive(i)
        assert not ledger.open and ledger.spent+s["probes"] == used
        s["freeze"] = agent.pause
    else:
        receive(n+delay)
        if bank.n > bank.closed:
            close(n+delay)
            receive(n+delay*2)
        assert bank.known+s["probes"] == used and bank.n == s["writes"]
        assert not bank.pending and not archive.event
    s.update(dict(n=n, streams=1, used=used, longest=max(longest, gap),
                  alarms=detector.alarms, depleted=int(pause_start is not None),
                  emptied=int(used == quota), edits=agent.probed))
    assert s["success"]+s["wrong"] == s["writes"] and used <= quota
    assert not s["stale"] and not s["blocked"] and s["steps"] <= n*budget
    return dict(s)


FIELDS = ("success", "wrong", "writes", "used", "freeze", "depleted", "renewals", "resume",
          "old", "after", "longest", "ok2", "violate", "warm", "over", "miss",
          "pre_n", "pre_bad", "postopp", "probes", "err2", "signature")


def run(names, arms, start, reps, n=24576, divisor=64, workers=8):
    quota = n//divisor
    seeds = {name: list(range(start+100*j, start+100*j+reps)) for j, name in enumerate(names)}
    jobs = [(name, seed, n, quota, arm) for name in names for seed in seeds[name] for arm in arms]
    sums, pairs = {}, {}
    fields = FIELDS
    if any(name in WATCH for name in names):
        fields += ("premature", "early_writes", "early_bad", "late_ok")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for (name, seed, _, _, arm), row in zip(jobs, pool.map(run_one, jobs)):
            key = name+"/"+arm
            sums.setdefault(key, Counter()).update(row)
            pairs.setdefault(key, []).append([row.get(x, 0) for x in fields])
    return dict(rows=sums, paired=pairs, fields=fields, seeds=seeds, n=n, quota=quota)


if __name__ == "__main__":
    print(json.dumps(run(["ordinary", "blind", "switch", "cold", "recovery", "tail"],
                         ["legacy", "base", "retro", "tail", "full", "common"],
                         382100, 3), separators=(",", ":"), sort_keys=True))
