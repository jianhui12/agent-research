"""按客户指定生成规律。在线算法只接收公开快照及本轮响应。"""
from dataclasses import dataclass
from hashlib import shake_128
from math import fsum
from struct import Struct

from .revise_world import World, _choose


_START = Struct(">14Q")
_REPLY = Struct(">2Q")
_SCALE = 1 << 53


@dataclass(frozen=True)
class Law:
    probs: tuple
    mute: tuple
    theta: tuple
    quit: float = .055
    rate: float = .20
    control: tuple | None = None
    censor: float = 0.

    def __post_init__(self):
        for field in ("probs", "mute", "theta", "control"):
            values = getattr(self, field)
            if field == "control" and values is None:
                continue
            values = tuple(values)
            if not values or any(not isinstance(x, (int, float)) or not 0 <= x <= 1 for x in values):
                raise ValueError(field)
            object.__setattr__(self, field, values)
        if len(self.probs) != 4 or len(self.mute) != 4 or abs(fsum(self.probs)-1) > 1e-12:
            raise ValueError("invalid latent law")
        if not (0 <= self.rate <= 1 and 0 <= self.quit <= self.quit+self.censor <= 1):
            raise ValueError("invalid amendment or exit probability")


class StreamWorld(World):
    """复用相邻授权与版本检查。公开版本含配送偏好，商品队列另计。"""

    def __init__(self, index, seed, law, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("invalid customer key")
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid budget")
        self._law = law
        self._key = f"dav-stream-59/{seed}/{index}/".encode("ascii")
        bits = _START.unpack(shake_128(self._key+b"start").digest(_START.size))
        u = tuple((x >> 11)/_SCALE for x in bits)
        self._initial = _choose(enumerate(law.probs), u[0])
        self._mute = u[1] < law.mute[self._initial]
        self._values = tuple(int(x*3) for x in u[2:8])+(0,)
        goal = list(self._values)
        pool = list(range(6))
        queue = []
        for j in range(self._initial):
            pos = pool.pop(int(u[8+j]*len(pool)))
            goal[pos] = (goal[pos]+1+int(u[11+j]*2)) % 3
            queue.append((pos, goal[pos]))
        self._queue, self._goal = tuple(queue), tuple(goal)
        self._version = self._changes = self._amendments = self._approvals = 0
        self._left = self._budget = budget
        self._counts = dict(P=0, V=0, C=0, A=0)
        self._last = self._ticket = self._approval = self._order = None
        self._stale = self._early = self._yes_revised = self._done = False

    def view(self):
        return dict(values=self._values, version=self._version, left=self._left,
                    ticket=self._ticket is not None, written=self._order is not None,
                    done=self._done)

    def _draw(self, channel, occurrence):
        key = self._key+f"{channel}/{occurrence}".encode("ascii")
        x, y = _REPLY.unpack(shake_128(key).digest(_REPLY.size))
        return (x >> 11)/_SCALE, (y >> 11)/_SCALE

    def _transition(self, action, ticket):
        if self._order is not None or action not in self._counts:
            return super()._transition(action, ticket)
        if (action == "A" and ticket is not None) or (action == "C" and not self._changes):
            return "blocked"
        counts = self._counts
        counts[action] += 1
        if action in ("V", "C"):
            turn = counts["V"]+counts["C"]
            exit_u, reply = self._draw("V", turn)
        else:
            exit_u, reply = self._draw(action, counts[action])
        law = self._law
        active = self._changes < self._initial
        if exit_u < law.quit + (law.censor if active else 0.):
            return "quit"

        if action in ("V", "C"):
            if action == "V" and not active:
                return "clear" if reply < .94 else "unsure"
            # 首次更正前的商品快照永远至少错一项，C 不更正当前草案。
            rates = law.control if action == "C" and law.control is not None else law.theta
            theta = rates[min(turn, len(rates))-1]
            detect = .93-.47*theta
            if reply >= detect:
                return "clear" if reply < detect+.012+.438*theta else "unsure"
            if action == "C":
                return "fixed"
        elif not active or self._mute or reply >= (.84 if action == "P" else .42):
            if action == "P":
                return "same"
            self._approvals += 1
            self._early |= active
            if (self._amendments < 2 and law.rate and
                    self._draw("amend", self._approvals)[0] < law.rate):
                self._amendments += 1
                self._version += 1
                self._values = self._values[:6]+(self._amendments,)
                self._goal = self._goal[:6]+(self._amendments,)
                self._approval = None
                return "amend"
            self._ticket = (self._left, self._version, self._values)
            self._approval = (self._version, self._values)
            return "yes"

        pos, value = self._queue[self._changes]
        self._values = self._values[:pos]+(value,)+self._values[pos+1:]
        self._changes += 1
        self._version += 1
        self._yes_revised |= self._approvals > 0
        return "change"

    def metrics(self):
        out = super().metrics()
        m = self._amendments
        out.update(changes=self._changes, repeat=int(self._changes >= 2),
                   controls=self._counts["C"], amendments=m, amended=int(m > 0),
                   double=int(m == 2), amended_ok=int(m > 0)*out["success"],
                   double_ok=int(m == 2)*out["success"])
        return out
