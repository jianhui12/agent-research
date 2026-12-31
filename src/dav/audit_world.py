"""会因询问产生新目标的订单模拟器。仅 view 和 step 供策略使用。"""
from dataclasses import dataclass
from hashlib import shake_128
from math import fsum
from struct import Struct


_PROFILE = Struct(">18Q")
_REPLY = Struct(">4Q")
_UNIT = 1 / (1 << 53)


def _prob(x):
    return type(x) in (int, float) and 0 <= x <= 1


@dataclass(frozen=True)
class Law:
    old: tuple = (.25, .3, .3, .15)
    sensitivity: tuple = (.9,)
    fresh: float = .15
    quit: float = .035
    amend: float = .15
    missing: float = 0.

    def __post_init__(self):
        for name in ("old", "sensitivity"):
            try:
                values = tuple(getattr(self, name))
            except TypeError as exc:
                raise ValueError(name) from exc
            if not values or not all(map(_prob, values)):
                raise ValueError(name)
            object.__setattr__(self, name, values)
        if len(self.old) != 4 or abs(fsum(self.old)-1) > 1e-12:
            raise ValueError("invalid initial error distribution")
        for name in ("fresh", "quit", "amend", "missing"):
            if not _prob(getattr(self, name)):
                raise ValueError(name)


class World:
    def __init__(self, index, seed, law, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("customer key")
        if type(budget) is not int or budget < 1 or not isinstance(law, Law):
            raise ValueError("budget or law")
        self._law = law
        self._key = f"dav65/{seed}/{index}/".encode("ascii")
        raw = _PROFILE.unpack(shake_128(self._key+b"profile").digest(_PROFILE.size))
        u = tuple((x >> 11)*_UNIT for x in raw)
        mass = 0.
        for k, p in enumerate(law.old):
            if p:
                self._initial = k
                mass += p
                if u[0] < mass:
                    break
        self._draft = tuple(int(3*x) for x in u[1:7])+(0,)
        self._goal = list(self._draft)
        # 预采样互异槽位及备选值。仅在新目标真实发生时修改私有目标。
        pool = list(range(6))
        self._slots = [pool.pop(int(x*len(pool))) for x in u[7:12]]
        self._alternatives = tuple((self._draft[j]+1+int(2*u[12+j])) % 3 for j in range(6))
        self._pending = []
        for slot in self._slots[:self._initial]:
            self._goal[slot] = self._alternatives[slot]
            self._pending.append((slot, 1))
        self._budget = budget
        self._steps = self._version = self._checks = self._offers = self._audits = 0
        self._amends = self._fresh = self._changes = self._first = self._approvals = 0
        self._ticket = self._last = self._order = self._approval = None
        self._done = self._early = self._stale = False

    def _draw(self, channel, ordinal):
        key = self._key+f"{channel}/{ordinal}".encode("ascii")
        a, b, c, d = _REPLY.unpack(shake_128(key).digest(_REPLY.size))
        return (a >> 11)*_UNIT, (b >> 11)*_UNIT, (c >> 11)*_UNIT, (d >> 11)*_UNIT

    def view(self):
        return dict(values=self._draft, version=self._version, ticket=self._ticket is not None,
                    left=self._budget-self._steps, written=self._order is not None, done=self._done)

    def step(self, action):
        if self._done:
            return "blocked"
        self._steps += 1
        ticket, self._ticket = self._ticket, None
        event = self._transition(action, ticket)
        self._last = event
        self._done = self._steps == self._budget or event in (
            "stop", "blocked", "quit", "missing", "receipt")
        if self._done:
            self._ticket = None
        return event

    def _transition(self, op, ticket):
        if op == "S":
            return "stop"
        if self._order is not None:
            return "receipt" if op == "R" else "blocked"
        if op in ("I", "W"):
            if self._last != "yes" or ticket != (self._steps, self._version, self._draft):
                return "blocked"
            if op == "I":
                return self._inspect()
            self._order = self._draft
            self._stale = self._approval != (self._version, self._order)
            return "written"
        if op in ("V", "T"):
            return self._check(op)
        if op != "A" or ticket is not None:
            return "blocked"
        self._offers += 1
        leave, reroute, _, _ = self._draw("A", self._offers)
        if leave < self._law.quit:
            return "quit"
        if self._amends < 2 and reroute < self._law.amend:
            self._amends += 1
            self._goal[6] = self._amends
            self._draft = self._draft[:6]+(self._amends,)
            self._version += 1
            return "amend"
        self._early |= bool(self._pending)
        self._approvals += 1
        self._approval = (self._version, self._draft)
        self._ticket = (self._steps+1, self._version, self._draft)
        return "yes"

    def _check(self, op):
        self._checks += 1
        leave, create, select, detect = self._draw("check", self._checks)
        law = self._law
        if leave < law.quit:
            return "quit"
        if self._fresh < 2 and create < law.fresh*(1. if op == "V" else .12):
            slot = self._slots[self._initial+self._fresh]
            self._fresh += 1
            self._goal[slot] = self._alternatives[slot]
            self._pending.append((slot, 2))
        s = law.sensitivity[min(self._checks, len(law.sensitivity))-1]
        if not self._pending or detect >= s:
            return "clear"
        j, source = self._pending.pop(int(select*len(self._pending)))
        if not self._first:
            self._first = source
        self._changes += 1
        self._version += 1
        self._draft = self._draft[:j]+(self._goal[j],)+self._draft[j+1:]
        return "change"

    def _inspect(self):
        self._audits += 1
        if self._draw("I", self._audits)[0] < self._law.missing:
            return "missing"
        sources = 0
        for _, source in self._pending:
            sources |= source
        if sources:
            self._pending.clear()
            self._draft = tuple(self._goal)
            self._version += 1
        return ("clean", "old", "new", "both")[sources]

    def metrics(self):
        if not self._done:
            raise RuntimeError("terminal evaluation only")
        wrote = self._order is not None
        wrong = wrote and self._order != tuple(self._goal)
        old = self._slots[:self._initial]
        new = self._slots[self._initial:self._initial+self._fresh]
        wrong_old = wrong and any(self._order[j] != self._goal[j] for j in old)
        wrong_new = wrong and any(self._order[j] != self._goal[j] for j in new)
        receipt = self._last == "receipt"
        success = int(wrote and not wrong and not self._stale and receipt)
        m = self._amends
        return dict(success=success, wrong=int(wrong), writes=int(wrote), stale=int(self._stale),
                    blocked=int(self._last == "blocked"), steps=self._steps, quit=int(self._last == "quit"),
                    missing=int(self._last == "missing"), receipt=int(receipt), amendments=m,
                    amended=int(m > 0), amended_ok=success*int(m > 0), double=int(m == 2),
                    double_ok=success*int(m == 2), checks=self._checks, offers=self._offers,
                    initial=self._initial, fresh=self._fresh, wrong_old=int(wrong_old),
                    wrong_new=int(wrong_new), audits=self._audits, early=int(self._early),
                    first_change=self._first, changes=self._changes, approvals=self._approvals)
