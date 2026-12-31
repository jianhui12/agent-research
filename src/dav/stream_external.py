"""独立的双货号模拟器。状态机和结账核对只依赖标准库。"""
from hashlib import blake2b
from struct import Struct


_TWO = Struct("<II")
_UNIT = 1 / (1 << 32)


def severity(kind, index):
    if kind not in ("ramp", "return", "missing"):
        raise ValueError("unknown stream")
    if index < 1536:
        return 0.
    if kind == "ramp":
        return min(1., (index-1535)/3072)
    return float(kind == "missing" or index < 3584)


def rates(hasty, level, turn):
    """条件于仍在场且核实对象确实错配，依次返回检出、误报无误的概率。"""
    d = level if turn > 1 else 0.
    if hasty:
        return .89-.42*d, .027+.383*d
    return .95-.43*d, .016+.304*d


def _invoice(x):
    # 两个货号各有三个四值属性。结账时逐件核对货号及配送选项。
    return (16*x[0]+4*x[1]+x[2], 16*x[3]+4*x[4]+x[5], x[6])


class External:
    def __init__(self, index, seed, kind, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("customer id")
        if type(budget) is not int or budget < 1:
            raise ValueError("budget")
        self._level = severity(kind, index)
        self._prefix = f"invoice64|{seed}|{index}|".encode()
        raw = blake2b(self._prefix+b"profile", digest_size=32).digest()
        # 客群逐渐转向赶时间的用户，即使渠道恢复，客群也不复原。
        trend = min(1., max(0., (index-1535)/3072))
        self._hasty = raw[0] < 70 + 120*trend
        self._drop = .068 if self._hasty else .023
        self._extra = .51 if kind == "missing" and index >= 1536 else 0.
        self._wanted = tuple(v % 4 for v in raw[1:7]) + (0,)
        self._draft = list(self._wanted)
        errors = []
        for j in range(3):
            if raw[7+j] < (191 if self._hasty else 74):
                slot = j + 3*(raw[10+j] % 2)
                self._draft[slot] = (self._draft[slot]+1+raw[13+j] % 3) % 4
                errors.append(slot)
        self._errors = sorted(errors, key=lambda k: raw[16+k])
        self._initial = len(errors)
        self._limit = budget
        self._actions = dict(P=0, V=0, C=0, A=0)
        self._steps = self._edits = self._shipping = self._approved = 0
        self._permit = self._sale = self._last = None
        self._early = self._revised = self._stale = self._done = False

    def _coins(self, channel, ordinal):
        msg = self._prefix+f"{channel}|{ordinal}".encode()
        a, b = _TWO.unpack(blake2b(msg, digest_size=8).digest())
        return a*_UNIT, b*_UNIT

    def view(self):
        return dict(values=tuple(self._draft), version=self._edits+self._shipping,
                    left=self._limit-self._steps, ticket=self._permit is not None,
                    written=self._sale is not None, done=self._done)

    def step(self, action):
        if self._done:
            return "blocked"
        self._steps += 1
        token, self._permit = self._permit, None
        event = self._advance(action, token)
        self._last = event
        self._done = self._steps >= self._limit or event in ("stop", "quit", "blocked", "receipt")
        if self._done:
            self._permit = None
        return event

    def _advance(self, op, token):
        if op == "S":
            return "stop"
        if self._sale is not None:
            return "receipt" if op == "R" else "blocked"
        if op == "W":
            current = (self._steps, self._edits, self._shipping, tuple(self._draft))
            if token != current or self._last != "yes":
                return "blocked"
            self._sale = _invoice(self._draft)
            self._stale = _invoice(token[3]) != self._sale
            return "written"
        if (op not in self._actions or (op == "C" and not self._edits)
                or (op == "A" and token is not None)):
            return "blocked"
        self._actions[op] += 1
        turn = self._actions["V"]+self._actions["C"]
        exit_u, reply = self._coins(op, turn if op in ("V", "C") else self._actions[op])
        if exit_u < self._drop + (self._extra if self._errors else 0.):
            return "quit"
        if op in ("V", "C"):
            if op == "V" and not self._errors:
                return "unsure" if reply < (.12 if self._hasty else .04) else "clear"
            hit, miss = rates(self._hasty, self._level, turn)
            if reply >= hit:
                return "clear" if reply < hit+miss else "unsure"
            if op == "C":
                return "fixed"
        elif op == "P":
            if not self._errors or reply >= (.28 if self._hasty else .81):
                return "same"
        elif not self._errors or reply >= (.06 if self._hasty else .51):
            self._approved += 1
            self._early |= bool(self._errors)
            if self._shipping < 2 and self._coins("route", self._approved)[0] < (
                    .30 if self._hasty else .12):
                self._shipping += 1
                self._draft[6] = self._shipping
                self._wanted = self._wanted[:6]+(self._shipping,)
                return "amend"
            self._permit = (self._steps+1, self._edits, self._shipping, tuple(self._draft))
            return "yes"
        slot = self._errors.pop()
        self._draft[slot] = self._wanted[slot]
        self._edits += 1
        self._revised |= self._approved > 0
        return "change"

    def metrics(self):
        if not self._done:
            raise RuntimeError("not terminal")
        wrote = self._sale is not None
        wrong = wrote and self._sale != _invoice(self._wanted)
        receipt = self._last == "receipt"
        ok = int(wrote and receipt and not wrong and not self._stale)
        n, s, a = self._edits, self._shipping, self._actions
        return dict(success=ok, wrong=int(wrong), writes=int(wrote), receipt=int(receipt),
                    early=int(self._early), stale=int(self._stale), blocked=int(self._last == "blocked"),
                    quit=int(self._last == "quit"), steps=self._steps, initial=self._initial,
                    changes=n, repeat=int(n >= 2), checks=a["V"], controls=a["C"], probes=a["P"],
                    offers=a["A"], approvals=self._approved, yes_revised=int(self._revised),
                    after_yes=ok*int(self._revised), amendments=s, amended=int(s != 0),
                    amended_ok=ok*int(s != 0), double=int(s == 2), double_ok=ok*int(s == 2))
