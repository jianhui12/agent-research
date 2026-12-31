"""在线控制器。协程只收到公开答复；不导入模拟器和终局评价。"""
from math import exp
from .panel_risk import Ledger, RATE
from .panel_prefix import Prefix
from .panel_mix import Lanes


V79 = ("buffer", "cautious", "both")
GUARDS = V79+("mix", "guard", "flat", "static", "sameRate", "fullBill")
PREFIX = ("joint", "noTrust", "prefix3", "always")+GUARDS


def cell(votes):
    return 2 if "1" in votes else int("?" in votes)


class Trust:
    """按原写入时间折旧，分开维护联合判决。仅用于路由，不用于发布保证。"""
    def __init__(self, span=2400):
        self.span = span
        self.counts = [[0., 0., 0] for _ in range(3)]
        self.reveal = .11
        self.trigger = .64

    def value(self, now, group):
        den, num, stamp = self.counts[group]
        age = exp((stamp-now)/self.span)
        return (num*age+16*(.018, .035, .08)[group])/(den*age+16)

    def observe(self, now, start, p, group, label):
        if now < start or not 0 < p <= 1:
            raise ValueError("invalid reference")
        den, num, stamp = self.counts[group]
        if now < stamp:
            raise ValueError("time reversal")
        decay = exp((stamp-now)/self.span)
        w = .02/p*exp((start-now)/self.span)
        self.counts[group] = [den*decay+w, num*decay+w*(label != "clean"), now]


class Agent:
    def __init__(self, arm, total, quota):
        if arm not in ("one", "two", "three", "strict", "raw", "adaptive", "frozen", "late")+PREFIX:
            raise ValueError(arm)
        self.arm, self.total = arm, total
        self.ledger = Ledger(quota, {"late": "late", "raw": "free"}.get(arm, "reserve"))
        if arm in PREFIX and arm != "fullBill":
            self.ledger = Prefix(quota, arm in ("buffer", "both"))
        self.signal, self.suspend, self.probed = .64, False, 0
        self.trust = Trust()
        self.mix = Lanes() if arm == "mix" else None
        self.pause = self.forfeit = 0
        self.depth = [0]*4
        self.last = None

    def decide(self, i, budget):
        self.last = None
        arm, bank, model = self.arm, self.ledger, self.trust
        if bank.mode != "free" and bank.cash+RATE < 1.:
            self.pause += 1
            yield "S"
            return
        adapt = arm in ("adaptive", "late", "frozen", "joint", "noTrust", "always")
        guard = arm in GUARDS
        adapt |= guard and arm != "static"
        learned = arm in V79 or arm in ("mix", "adaptive", "late", "joint", "always", "guard", "sameRate", "fullBill")
        joint = guard or arm in ("joint", "noTrust", "always")
        cautious = arm in ("cautious", "both")
        careful = guard and model.trigger < (.67 if cautious else .603)
        if joint and self.suspend and arm != "always":
            reply = yield "T"
            self.probed += 1
            if reply != "quit":
                self.signal += (int(reply == "change")-self.signal)/14
                self.suspend = self.signal < .38
                yield "S"
            return
        risk = model.value(i, 0) if learned else .018
        if self.mix:
            risk, _ = self.mix.forecast(model.trigger, 0, risk)
        if adapt:
            # 由独立回溯估计和公开的二次揭示信号共同决定追问深度。
            high = model.reveal > .205 or model.trigger < .44
            medium = model.reveal > .105 or model.trigger < .59
            need = 1+int(medium or high or risk > .032)+int(high or risk > .055)
            if joint:
                need = 1+int(model.trigger < .635 or model.reveal > .105 or risk > .028)
                need += int(high or model.trigger < .575 or risk > .038)
                if model.trigger < .50 or risk > .058:
                    need = 4
            if careful:
                need = 3+int(model.trigger < .505 or risk > .046)
            if cautious:
                need = max(2, need)
            if bank.cash < 80:
                need = min(4, need+1)
        else:
            need = {"two": 2, "three": 3, "prefix3": 3, "static": 3, "strict": 2}.get(arm, 1)
        self.depth[need-1] += 1
        left = budget
        edits = streak = turns = 0
        retry = False
        while left >= 6:
            goal = need
            if adapt and i % 12 == 0 and not retry:
                goal = max(goal, 2)
            if retry:
                goal = max(1, need-1)
            while left > 5:
                ans = yield "T"
                left -= 1
                if ans == "quit":
                    return
                turns += 1
                if turns == 1:
                    model.trigger += (int(ans == "change")-model.trigger)/128
                    if joint:
                        self.signal += (int(ans == "change")-self.signal)/14
                        self.suspend = self.signal < .205
                if streak == 1 and not retry:
                    model.reveal += (int(ans == "change")-model.reveal)/48
                edits += ans == "change"
                streak = streak+1 if ans == "clear" else 0
                if adapt and joint and not careful and edits >= 2 and streak >= 1 and not retry:
                    break
                if streak >= goal or (adapt and edits >= 3 and not retry and not careful):
                    break
            if left < 5:
                break
            while left >= 5:
                ans = yield "A"
                left -= 1
                if ans == "quit":
                    return
                if ans == "yes":
                    break
            if ans != "yes":
                break
            votes = yield "P"
            left -= 1
            if "?" in votes and left >= 4 and "1" not in votes:
                votes = yield "L"
                left -= 1
            g = cell(votes)
            q = model.value(i, g) if learned else (.018, .035, .08)[g]
            if self.mix:
                q, self.token = self.mix.forecast(model.trigger, g, q)
            allow = g < 2 and (arm != "strict" or g == 0)
            if adapt:
                # 只有含一张明确放行票且澄清充足时才可接纳分歧。
                strong = edits >= 3 or streak >= 2
                if g == 2:
                    allow = "0" in votes and strong and q <= .10 and bank.cash > 110
                elif g == 1:
                    allow = (votes != "??" or strong) and (q <= .065 or strong)
                if joint and g == 2 and edits < 3:
                    allow &= streak >= 3 and model.trigger >= .60
                if (careful or cautious) and g == 2:
                    allow = False
            if not allow:
                retry, streak = True, 0
                continue
            while left >= 3:
                ans = yield "A"
                left -= 1
                if ans == "quit":
                    return
                if ans == "yes":
                    # 所有抽签均在确定 W 后由实验层独立触发。
                    room = bank.quota-bank.spent
                    pace = room/max(1, self.total-i)
                    request = min(.12, 1.20*pace)
                    if learned:
                        request = min(.12, request*(.94 if g == 0 else 1.27))
                    if arm in PREFIX:
                        request = min(.08, 1.12*pace)
                        if learned and arm != "sameRate":
                            request = min(.1, request*(.96 if g == 0 else 1.22))
                    quote = bank.quote(request, q)
                    if quote is None:
                        raise AssertionError("missing preflight")
                    self.last = g, quote, q, votes
                    if (yield "W") != "written":
                        raise AssertionError("write")
                    yield "R"
                    return
            break
        self.forfeit += 1
        yield "S"
