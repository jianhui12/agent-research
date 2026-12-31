"""双件订单迁移环境。仅使用标准库，按顾客、动作和次数生成独立随机量。"""
from hashlib import blake2b
from struct import Struct


_PACK = Struct("<8I")
_UNIT = 1 / (1 << 32)


class ShiftWorld:
    def __init__(self, index, seed, law, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("invalid customer")
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid budget")
        if law not in ("cluster", "switch", "tainted"):
            raise ValueError("unknown stream")
        self._key = f"shift77|{seed}|{index}|".encode("ascii")
        self._tainted = law == "tainted"
        self._shock = law != "cluster" and (index//512) % 2 == 1
        # 客群每 128 人变一次，核查盲点则对同一位顾客持续。
        p = self._rng("profile", 0)
        self._hard = p[0] < (.52 if (index//128+seed) % 2 else .18)
        blind = (.23 if self._hard else .065) if self._shock else (.12 if self._hard else .018)
        self._blind = p[1] < blind
        self._exit = .053 if self._hard else .019
        self._move = .29 if self._hard else .11
        self._birth = .065 if self._hard else .014
        self._sensitivity = ((.34 if self._hard else .59) if self._shock
                             else (.69 if self._hard else .92))
        # 三类属性分别抽取初始冲突，优先集中在同一件商品上。
        preferred = int(p[2] < .5)
        self._work = []
        for j in range(3):
            if p[3+j] < (.63 if self._hard else .29):
                item = preferred if p[6+j % 2] < .76 else 1-preferred
                self._work.append(3*item+j)
        self._old = frozenset(self._work)
        self._new = []
        options = self._rng("options", 0)
        self._unused = sorted(set(range(6))-self._old, key=options.__getitem__)
        attrs = self._rng("cart", 0)
        self._cart = [int(3*x) for x in attrs[:6]]
        self._target = self._cart.copy()
        alt = self._rng("alternative", 0)
        self._alt = [(v+1+int(alt[j] < .5)) % 3 for j, v in enumerate(self._cart)]
        for j in self._work:
            self._target[j] = self._alt[j]
        self._budget = budget
        self._clock = self._edits = self._questions = self._route = self._first = 0
        self._offers = self._issued = self._panels = self._waits = 0
        self._panel_bad = self._clear = self._bad_clear = 0
        self._signed = self._order = self._last = self._delayed = self._review = None
        self._end = self._early = self._stale = False

    def _rng(self, kind, n):
        b = self._key+f"{kind}|{n}".encode("ascii")
        return tuple(x*_UNIT for x in _PACK.unpack(blake2b(b, digest_size=_PACK.size).digest()))

    def _bill(self):
        return tuple(self._cart[:3]), tuple(self._cart[3:]), self._route

    def view(self):
        return dict(values=tuple(self._cart)+(self._route,), version=self._edits+self._route,
                    ticket=self._signed is not None, left=self._budget-self._clock,
                    written=self._order is not None, done=self._end)

    def _ask(self):
        self._review = None
        self._questions += 1
        z = self._rng("T", self._questions)
        if z[0] < self._exit:
            return "quit"
        if len(self._new) < 2 and z[1] < self._birth:
            j = self._unused.pop()
            self._new.append(j)
            self._target[j] = self._alt[j]
            self._work.append(j)
        if self._work and z[2] < self._sensitivity:
            j = self._work.pop(0)
            self._cart[j] = self._target[j]
            self._edits += 1
            if not self._first:
                self._first = 1 if j in self._old else 2
            return "change"
        return "clear"

    def _offer(self):
        self._offers += 1
        z = self._rng("A", self._offers)
        if z[0] < self._exit:
            return "quit"
        if self._route < 2 and z[1] < self._move:
            self._route += 1
            return "amend"
        self._early |= self._cart != self._target
        self._issued += 1
        self._signed = (self._clock, self._edits, self._bill())
        return "yes"

    def _review_pair(self):
        self._panels += 1
        z = self._rng("P", self._panels)
        dirty = self._cart != self._target
        self._review = (self._panels, dirty)
        self._panel_bad += dirty
        if dirty:
            alarm = (0., 0.) if self._blind else ((.83, .68) if self._hard else (.95, .91))
        else:
            alarm = (.085, .065) if self._hard else (.025, .04)
        # 同一次核查可能出现共同拥堵，两个结果都晚一轮。
        busy = z[6] < (.19 if self._hard else .055)
        initial, after = [], []
        for j in range(2):
            silent = z[2+j] < ((.08, .12) if self._hard else (.025, .04))[j]
            verdict = "?" if silent else str(int(z[j] < alarm[j]))
            after.append(verdict)
            initial.append("?" if busy or z[4+j] < (.12, .08)[j] else verdict)
        if "?" in initial:
            self._delayed = "".join(after)
        return "".join(initial)

    def reference(self):
        if self._review is None:
            raise RuntimeError("no current panel")
        serial, bad = self._review
        u, v, drop, flip, *_ = self._rng("sample", serial)
        lag = 1+int(16*(max(u, v) if bad else min(u, v)))
        if bad:
            loss = .02 if self._tainted else (.09 if self._hard else .035)
            hide = .93 if self._tainted else (.08 if self._hard else .035)
            label = "clean" if flip < hide else "bad"
        else:
            loss = .035 if self._hard else .01
            label = "bad" if flip < (.014 if self._hard else .005) else "clean"
        return lag, "missing" if drop < loss else label

    def step(self, action):
        if self._end:
            return "blocked"
        self._clock += 1
        auth, self._signed = self._signed, None
        delayed, self._delayed = self._delayed, None
        reply = "blocked"
        if action == "S":
            reply = "stop"
        elif self._order is not None:
            if action == "R":
                reply = "receipt"
        elif action == "T":
            reply = self._ask()
        elif action == "A" and auth is None:
            reply = self._offer()
        elif action == "L" and delayed is not None:
            self._waits += 1
            reply = delayed
        elif action in ("P", "W") and auth is not None:
            bill = self._bill()
            if auth == (self._clock-1, self._edits, bill) and self._last == "yes":
                if action == "P":
                    reply = self._review_pair()
                else:
                    self._order = bill
                    self._stale = self._order != auth[2]
                    reply = "written"
        if reply == "00":
            self._clear += 1
            self._bad_clear += self._review[1]
        self._last = reply
        self._end = self._clock >= self._budget or reply in ("stop", "blocked", "receipt", "quit")
        if self._end:
            self._signed = None
        return reply

    def metrics(self):
        if not self._end:
            raise RuntimeError("unfinished customer")
        receipt = self._last == "receipt"
        sold = self._order is not None
        wrong = wrong_old = wrong_new = False
        if sold:
            a, b, route = self._order
            actual = a+b
            wrong = route != self._route or actual != tuple(self._target)
            wrong_old = any(actual[j] != self._target[j] for j in self._old)
            wrong_new = any(actual[j] != self._target[j] for j in self._new)
        ok = int(receipt and sold and not wrong and not self._stale)
        m = self._route
        return dict(success=ok, wrong=int(wrong), writes=int(sold), stale=int(self._stale),
                    blocked=int(self._last == "blocked"), steps=self._clock, quit=int(self._last == "quit"),
                    missing=0, receipt=int(receipt), amendments=m, amended=int(m > 0), amended_ok=ok*int(m > 0),
                    double=int(m == 2), double_ok=ok*int(m == 2), checks=self._questions,
                    offers=self._offers, initial=len(self._old), fresh=len(self._new),
                    wrong_old=int(wrong_old), wrong_new=int(wrong_new), audits=0, early=int(self._early),
                    first_change=self._first, changes=self._edits, approvals=self._issued,
                    panels=self._panels, waits=self._waits, panel_bad=self._panel_bad,
                    panel_clear=self._clear, both_clear_bad=self._bad_clear)
