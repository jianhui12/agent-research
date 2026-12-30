"""允许多次修订的双商品交互模拟。策略只接收 view() 和 step() 的结果。"""
from hashlib import shake_128
from struct import Struct

from .revise_model import kernel, prior


_DRAWS = Struct(">13Q")
_SCALE = 1 << 53


def _choose(pairs, u):
    """按给定顺序逆变换抽样。允许零质量事件和末位浮点误差。"""
    total = 0.
    last = None
    for label, probability in pairs:
        if probability > 0:
            last = label
            total += probability
            if u < total:
                return label
    if last is None or abs(total-1.) > 1e-12:
        raise ValueError("insufficient probability mass")
    return last


class World:
    """同一客户可从相同参数重建。在交互前固定最终意图与修订顺序。"""

    def __init__(self, index, seed, model, band, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("invalid customer key")
        if type(band) is not int or band not in (0, 1):
            raise ValueError("invalid band")
        if type(budget) is not int or budget < 1:
            raise ValueError("invalid budget")
        self._key = f"dav-revise-53/{seed}/{index}/".encode("ascii")
        bits = _DRAWS.unpack(shake_128(self._key+b"initial").digest(_DRAWS.size))
        u = tuple((x >> 11)/_SCALE for x in bits)
        state = _choose(enumerate(prior(model, band)), u[0])
        self._initial, self._mute = divmod(state, 2)
        self._model, self._band = model, band
        self._values = tuple(int(x*3) for x in u[1:7])
        pool = list(range(6))
        queue = []
        goal = list(self._values)
        for i in range(self._initial):
            pos = pool.pop(int(u[7+i]*len(pool)))
            goal[pos] = (goal[pos]+1+int(u[10+i]*2)) % 3
            queue.append((pos, goal[pos]))
        self._queue, self._goal = tuple(queue), tuple(goal)
        self._version = self._approvals = 0
        self._left = self._budget = budget
        self._counts = {"P": 0, "V": 0, "A": 0}
        self._last = self._ticket = self._approval = self._order = None
        self._stale = self._early = self._yes_revised = self._done = False

    def view(self):
        return dict(values=self._values, band=self._band, left=self._left,
                    version=self._version, ticket=self._ticket is not None,
                    written=self._order is not None, done=self._done)

    def step(self, action):
        if self._done:
            return "blocked"
        ticket, self._ticket = self._ticket, None
        self._left -= 1
        event = self._transition(action, ticket)
        self._last = event
        self._done = self._left == 0 or event in ("quit", "stop", "receipt", "blocked")
        if self._done:
            self._ticket = None
        return event

    def _transition(self, action, ticket):
        if action == "S":
            return "stop"
        if self._order is not None:
            return "receipt" if action == "R" else "blocked"
        if action == "W":
            if ticket != (self._left+1, self._version, self._values):
                return "blocked"
            self._order = self._values
            self._stale = (self._last != "yes"
                           or self._approval != (self._version, self._order))
            return "written"
        if action not in self._counts or (action == "A" and ticket is not None):
            return "blocked"

        self._counts[action] += 1
        key = self._key + f"{action}/{self._counts[action]}".encode("ascii")
        u = (int.from_bytes(shake_128(key).digest(8), "big") >> 11)/_SCALE
        k = self._initial-self._version
        response = kernel(self._model, action, k, self._mute)
        event = _choose(response.items(), u)
        if event == "change":
            if not k:
                raise ValueError("change without pending revision")
            self._yes_revised |= self._approvals > 0
            pos, value = self._queue[self._version]
            self._values = self._values[:pos] + (value,) + self._values[pos+1:]
            self._version += 1
        elif event == "yes" and action == "A":
            self._approvals += 1
            self._early |= self._values != self._goal
            self._ticket = (self._left, self._version, self._values)
            self._approval = (self._version, self._values)
        elif event != "quit" and (action, event) not in (
                ("P", "same"), ("V", "clear"), ("V", "unsure")):
            raise ValueError("unexpected response")
        return event

    def metrics(self):
        if not self._done:
            raise RuntimeError("terminal outcomes are unavailable before termination")
        writes = self._order is not None
        wrong = writes and self._order != self._goal
        receipt = self._last == "receipt"
        success = writes and not wrong and not self._stale and receipt
        return dict(
            success=int(success), wrong=int(wrong), writes=int(writes),
            early=int(self._early), blocked=int(self._last == "blocked"),
            stale=int(self._stale), quit=int(self._last == "quit"),
            steps=self._budget-self._left, changes=self._version,
            initial=self._initial, checks=self._counts["V"], probes=self._counts["P"],
            offers=self._counts["A"], after_yes=int(success and self._yes_revised),
            receipt=int(receipt), approvals=self._approvals,
            yes_revised=int(self._yes_revised), repeat=int(self._version >= 2),
        )
