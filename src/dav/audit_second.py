"""独立双货号环境。商品状态用两个三进制货号编码，核验与结账分离。"""
from hashlib import blake2s
from struct import Struct


_WEIGHTS = (1, 3, 9, 27, 81, 243)
_CODES = tuple(tuple((x // w) % 3 for w in _WEIGHTS) for x in range(729))
_FOUR = Struct("<4I")
_U = 1 / (1 << 32)


def _replace(code, j, value):
    return code + (value-_CODES[code][j])*_WEIGHTS[j]


def _invoice(code, route):
    return (code % 27, code // 27, route)


def _regime(kind, index, seed):
    if kind not in ("reverse", "bursts", "loss", "corrupt"):
        raise ValueError("unknown kind")
    if not 2048 <= index < 6144:
        return "base", .84, .96
    if kind == "reverse":
        return kind, .97, .05
    if kind == "loss":
        return kind, .62, .52
    if kind == "corrupt":
        return kind, .05, .02
    # 每 128 人一块，停用其中一段连续的 32 人，起点随块与流变化。
    block, offset = divmod(index-2048, 128)
    start = 32*((seed+3*block) % 4)
    if start <= offset < start+32:
        return kind, 0., 0.
    return (kind, .76, .46) if (seed+block) % 2 else (kind, .44, .92)


class World:
    def __init__(self, index, seed, kind, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("customer key")
        if type(budget) is not int or budget < 1:
            raise ValueError("budget")
        self._mode, self._v, self._t = _regime(kind, index, seed)
        self._prefix = f"two-sku|69|{seed}|{index}|".encode("ascii")
        raw = blake2s(self._prefix+b"customer").digest()
        cutoff = 86
        if self._mode == "bursts":
            cutoff = 220 if (index//128+seed) % 2 else 32
        self._impulsive = raw[0] < cutoff
        self._drop = .052 if self._impulsive else .022
        self._move = .26 if self._impulsive else .10
        self._initial = sum(b < (196 if self._impulsive else 93) for b in raw[1:4])
        self._sku = self._wanted = int.from_bytes(raw[4:8], "little") % 729
        self._free = sorted(range(6), key=lambda j: raw[8+j])
        self._jump = raw[14:20]
        self._origin = [0]*6
        for _ in range(self._initial):
            self._introduce(1)
        self._limit = budget
        self._time = self._revision = self._route = self._births = self._first = 0
        self._questions = self._requests = self._licenses = self._inspections = self._edits = 0
        self._seal = self._sale = self._event = None
        self._premature = self._closed = self._stale = False

    def _introduce(self, origin):
        j = self._free.pop()
        self._origin[j] = origin
        target = (_CODES[self._wanted][j]+1+self._jump[j] % 2) % 3
        self._wanted = _replace(self._wanted, j, target)

    def _coins(self, lane, n):
        key = self._prefix+f"{lane}|{n}".encode("ascii")
        a, b, c, d = _FOUR.unpack(blake2s(key, digest_size=16).digest())
        return a*_U, b*_U, c*_U, d*_U

    def view(self):
        return dict(values=_CODES[self._sku]+(self._route,), version=self._revision,
                    ticket=self._seal is not None, left=self._limit-self._time,
                    written=self._sale is not None, done=self._closed)

    def _unresolved(self):
        target, offer = _CODES[self._wanted], _CODES[self._sku]
        return [j for j in range(6) if target[j] != offer[j]]

    def _question(self, op):
        self._questions += 1
        quit_u, impulse, response, pick = self._coins("Q", self._questions)
        if quit_u < self._drop:
            return "quit"
        if op == "V":
            birth = .48 if self._impulsive else .21
            sensitivity = self._v
        else:
            birth = .06 if self._impulsive else .012
            sensitivity = self._t
        if self._births < 2 and impulse < birth:
            self._introduce(2)
            self._births += 1
        if response >= sensitivity or self._wanted == self._sku:
            return "clear"
        remaining = self._unresolved()
        j = remaining[int(pick*len(remaining))]
        self._sku = _replace(self._sku, j, _CODES[self._wanted][j])
        self._first = self._first or self._origin[j]
        self._edits += 1
        self._revision += 1
        return "change"

    def _approve(self):
        self._requests += 1
        u, shift, _, _ = self._coins("A", self._requests)
        if u < self._drop:
            return "quit"
        if self._route < 2 and shift < self._move:
            self._route += 1
            self._revision += 1
            return "amend"
        self._premature |= self._wanted != self._sku
        self._licenses += 1
        self._seal = (self._time, self._revision, _invoice(self._sku, self._route))
        return "yes"

    def _inspect(self):
        self._inspections += 1
        lost, false_clear, _, _ = self._coins("I", self._inspections)
        dirty = self._sku != self._wanted
        if self._mode == "loss" and lost < (.78 if dirty else .02):
            return "missing"
        if not dirty or (self._mode == "corrupt" and false_clear < .95):
            return "clean"
        sources = {self._origin[j] for j in self._unresolved()}
        self._sku = self._wanted
        self._revision += 1
        if len(sources) == 2:
            return "both"
        return "old" if 1 in sources else "new"

    def step(self, action):
        if self._closed:
            return "blocked"
        auth, self._seal = self._seal, None
        self._time += 1
        event = "blocked"
        if action == "S":
            event = "stop"
        elif self._sale is not None:
            if action == "R":
                event = "receipt"
        elif action in ("V", "T"):
            event = self._question(action)
        elif action == "A" and auth is None:
            event = self._approve()
        elif action in ("I", "W") and auth is not None:
            bill = _invoice(self._sku, self._route)
            if self._event == "yes" and auth == (self._time-1, self._revision, bill):
                if action == "I":
                    event = self._inspect()
                else:
                    self._sale = bill
                    self._stale = auth[-1] != self._sale
                    event = "written"
        self._event = event
        self._closed = self._time == self._limit or event in (
            "quit", "missing", "receipt", "blocked", "stop")
        if self._closed:
            self._seal = None
        return event

    def metrics(self):
        if not self._closed:
            raise RuntimeError("unfinished order")
        sold = self._sale is not None
        wrong = sold and self._sale != _invoice(self._wanted, self._route)
        causes = set()
        if wrong:
            a, b, _ = self._sale
            received = _CODES[a+27*b]
            for j, expected in enumerate(_CODES[self._wanted]):
                if received[j] != expected:
                    causes.add(self._origin[j])
        receipt = self._event == "receipt"
        good = int(receipt and sold and not self._stale and not wrong)
        m = self._route
        return dict(success=good, wrong=int(wrong), writes=int(sold), stale=int(self._stale),
                    blocked=int(self._event == "blocked"), steps=self._time, quit=int(self._event == "quit"),
                    missing=int(self._event == "missing"), receipt=int(receipt), amendments=m,
                    amended=int(m > 0), amended_ok=good*int(m > 0), double=int(m == 2),
                    double_ok=good*int(m == 2), checks=self._questions, offers=self._requests,
                    initial=self._initial, fresh=self._births, wrong_old=int(1 in causes),
                    wrong_new=int(2 in causes), audits=self._inspections, early=int(self._premature),
                    first_change=self._first, changes=self._edits, approvals=self._licenses)
