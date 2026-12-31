"""在旧错积压时才启动随机对照，以公开更正率差选择下一位客户的问法。"""
from concurrent.futures import ProcessPoolExecutor
import json

from .audit_calibrate import Calibrated
from .audit_hold import ARMS, BASE, N, REPS, interval
from .audit_run import stream
from .audit_second import World as External
from .audit_world import World, Law

SET = ("steady", "birth", "late", "joint", "zero", "back",
       "reverse", "bursts", "loss", "induced")
ARMS72 = ("select", "blind", "dav", "neutral", "stay")


class Test:
    def __init__(self):
        self.current = "T"
        self.n = self.pilots = 0
        self.capital = 0.
        self.moved = []

    def record(self, channel, changed, clock):
        x = (1 if channel == "V" else -1)*(1 if changed else -1)
        factor = 1+.58*(x-.20) if self.current == "T" else 1+.45*(.40-x)
        self.n += 1
        self.pilots += 1
        j, n = len(self.moved)+1, self.n
        self.capital = (self.capital+1/(n*(n+1)))*factor
        if self.capital+1/(n+1) >= j*(j+1)/.05:
            self.current = "V" if self.current == "T" else "T"
            self.n = 0
            self.capital = 0.
            self.moved.append(clock)


class Select(Calibrated):
    def __init__(self, policy, n, cap, draw):
        super().__init__(policy, n, cap, draw)
        self.test = Test()
        self.pilot = False
        self.only_public = False

    def choose(self):
        h = self.h["T"]
        suspect = h.first < .42 and (self.only_public or h.old/h.mass > .065)
        chance = .32 if self.test.current == "V" else (.55 if suspect else 0.)
        # 先确定入选，再抽公平硬币。首轮退出也在分母内。
        self.pilot = self.draw() < chance if chance else False
        c = ("V" if self.draw() < .5 else "T") if self.pilot else self.test.current
        m = self.h[c]
        pressure = m.old/m.mass
        need = 2+int(pressure > .045 or self.book.cash < 21)+int(pressure > .12)
        return c, need

    def observe(self, before, op, event, after):
        if self.pilot and self.turn == 0 and op in ("V", "T"):
            self.test.record(op, event == "change", self.clock)
        super().observe(before, op, event, after)


def induced(index, seed, kind, budget):
    # 与第一模拟器协议一致。即使无大量旧错，推荐也能显著增加更正。
    return World(index, seed, Law((.98, .02, 0., 0.), (.91,), .99, .03, .16), budget)


def trial(job):
    j, k = job
    case = SET[j]
    seed = 121101+100*j+k
    engine = induced if j == 9 else External if j >= 6 else None
    result = {}
    for arm in ARMS72:
        log = []
        if arm in ("select", "blind"):
            policy = BASE

            def factory(rule, n, cap, draw):
                a = Select(rule, n, cap, draw)
                a.only_public = arm == "blind"
                log.append(a)
                return a
        else:
            policy, factory = ARMS[arm]
        m = stream(case, seed, N, policy, 1024, engine, factory)
        t = log[0].test if log else None
        result[arm] = capture(m, t)
    return result


KEYS = ("success", "wrong", "writes", "audits", "steps", "limited", "v", "pilots", "low",
        "violation", "over", "pre", "shock", "tail", "refused", "stale", "blocked", "score_n",
        "score_sum", "score_bad", "score_sq", "raw_sum", "raw_sq")


def capture(m, test):
    # 保留 Counter 的零计数，尤其没有恢复段的整流任务。
    row = {k: m[k] for k in KEYS}
    row["pilots"] = test.pilots if test else 0
    row["changes_at"] = test.moved if test else []
    return row


def main():
    jobs = [(j, k) for j in range(len(SET)) for k in range(REPS)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(trial, jobs))
    data = {}
    for j, case in enumerate(SET):
        blocks = results[j*REPS:(j+1)*REPS]
        rows = {}
        for a in ARMS72:
            items = [b[a] for b in blocks]
            rows[a] = dict(total=[round(sum(t[key] for t in items), 6) for key in KEYS],
                           raw=[[t["success"], t["wrong"], t["limited"]] for t in items],
                           switches=[t["changes_at"] for t in items] if a in ("select", "blind") else [])
        data[case] = rows
    diffs = {}
    for a in ARMS72[1:]:
        diffs[a] = {}
        for label, ids in (("first", range(6)), ("transfer", range(6, 9)),
                           ("stress", [9]), ("all", range(10))):
            diffs[a][label] = {key: interval([100*sum(
                results[j*REPS+k]["select"][key]-results[j*REPS+k][a][key] for j in ids)
                /(N*len(ids)) for k in range(REPS)]) for key in ("success", "wrong", "limited")}
    print(json.dumps(dict(n=N, reps=REPS, keys=KEYS, data=data, diffs=diffs), separators=(",", ":")))


if __name__ == "__main__":
    main()
