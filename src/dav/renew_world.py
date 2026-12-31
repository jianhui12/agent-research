"""偏好导入故障。用户的真实目标与服务侧共用的记录分别保存。"""
from hashlib import sha256
from itertools import product
from struct import Struct


_ITEMS = tuple(product(range(3), repeat=6))
_LIMIT = (1 << 64) // len(_ITEMS) * len(_ITEMS)
_WORDS = Struct(">8I")
_U = 1 / (1 << 32)


def _basket(key):
    # 拒绝末端不完整区间，使三值槽位循环平移后仍服从同一均匀分布。
    digest = sha256(key+b"basket").digest()
    while True:
        x = int.from_bytes(digest[:8], "big")
        if x < _LIMIT:
            return _ITEMS[x % len(_ITEMS)]
        digest = sha256(digest).digest()


def _incident(index, law):
    if law == "normal":
        return False
    if law == "recovery":
        return 8192 <= index < 16384
    if law == "tail":
        return index >= 8192
    raise ValueError("unknown law")


class RenewWorld:
    def __init__(self, index, seed, law, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("invalid customer key")
        if type(budget) is not int or budget <= 0:
            raise ValueError("invalid step limit")
        self._key = f"dav81:{seed}:{index}:".encode("ascii")
        raw = sha256(self._key+b"profile").digest()
        self._complex = raw[0] < 80
        fault = _incident(index, law) and raw[1] < 80
        # 一个槽位来自存档偏好，余下五个供初始错配及后续新目标使用。
        rank = sorted(range(6), key=lambda j: raw[j+2])
        archive = rank[0]
        cutoff = 164 if self._complex else 91
        n = int(raw[8] < cutoff)+int(raw[9] < cutoff)
        self._original = set(rank[1:1+n])
        self._spare = rank[1+n:3+n]
        self._later = set()
        self._delta = tuple(1+(x & 1) for x in raw[10:16])
        self._truth = list(_basket(self._key))
        self._record = self._truth.copy()
        self._draft = self._truth.copy()
        for j in self._original:
            self._draft[j] = (self._truth[j]+self._delta[j]) % 3
        if fault:
            self._original.add(archive)
            default = (self._truth[archive]+self._delta[archive]) % 3
            self._record[archive] = self._draft[archive] = default
        self._budget = budget
        self._spent = self._rev = self._shipping = self._first = 0
        self._asks = self._offers = self._approvals = self._edits = 0
        self._panels = self._waits = self._bad = self._clear = self._miss = 0
        self._auth = self._written = self._last = self._report = self._pending = None
        self._premature = self._ended = self._stale = False

    def _draw(self, stream, number):
        key = self._key+f"{stream}:{number}".encode("ascii")
        return tuple(x*_U for x in _WORDS.unpack(sha256(key).digest()))

    def view(self):
        return dict(values=tuple(self._draft)+(self._shipping,), version=self._rev,
                    ticket=self._auth is not None, left=self._budget-self._spent,
                    written=self._written is not None, done=self._ended)

    def _invoice(self):
        return tuple(self._draft[:3]), tuple(self._draft[3:]), self._shipping

    def _talk(self, op):
        if op == "T":
            self._report = None
            self._asks += 1
            z = self._draw("T", self._asks)
        else:
            self._offers += 1
            z = self._draw("A", self._offers)
        if z[0] < (.043 if self._complex else .017):
            return "quit"
        if op == "A":
            if self._shipping < 2 and z[1] < (.25 if self._complex else .12):
                self._shipping += 1
                self._rev += 1
                return "amend"
            self._premature |= self._draft != self._truth
            self._approvals += 1
            self._auth = (self._spent+1, self._rev, self._invoice())
            return "yes"
        if self._spare and z[1] < (.067 if self._complex else .03):
            j = self._spare.pop()
            self._later.add(j)
            self._truth[j] = self._record[j] = (self._draft[j]+self._delta[j]) % 3
        if self._draft == self._record or z[2] >= (.65 if self._complex else .88):
            return "clear"
        visible = [j for j in range(6) if self._draft[j] != self._record[j]]
        j = visible[int(z[3]*len(visible))]
        self._draft[j] = self._record[j]
        self._first = self._first or (2 if j in self._later else 1)
        self._rev += 1
        self._edits += 1
        return "change"

    def _review(self):
        self._panels += 1
        z = self._draw("P", self._panels)
        visible = self._draft != self._record
        self._report = ("P", self._panels, visible)
        wrong = self._draft != self._truth
        self._bad += wrong
        if visible:
            rates = (.83, .75) if self._complex else (.90, .84)
            if z[6] < (.07 if self._complex else .02):
                rates = (0., 0.)
        else:
            rates = (.025, .055)
        early, late = "", ""
        for j in (0, 1):
            answer = "1" if z[j] < rates[j] else "0"
            if z[2+j] < (.045, .07)[j]:
                answer = "?"
            late += answer
            early += "?" if z[4+j] < (.21, .13)[j] else answer
        if "?" in early:
            self._pending = (late, wrong)
        if early == "00":
            self._clear += 1
            self._miss += wrong
        return early

    def reference(self):
        """实验器按最近的商品快照取同源信号。P 后或直接写入后可读。"""
        if self._report is None:
            raise RuntimeError("no eligible snapshot")
        op, n, visible = self._report
        u, drop, error, *_ = self._draw("ref-"+op, n)
        lag = 1+int(16*u)
        if drop < (.025 if visible else .02):
            return lag, "missing"
        alarm = error >= .055 if visible else error < .01
        return lag, "bad" if alarm else "clean"

    def step(self, action):
        if self._ended:
            return "blocked"
        self._spent += 1
        ticket, self._auth = self._auth, None
        pending, self._pending = self._pending, None
        out = "blocked"
        if action == "S":
            out = "stop"
        elif self._written is not None:
            if action == "R":
                out = "receipt"
        elif action == "T" or (action == "A" and ticket is None):
            out = self._talk(action)
        elif action == "L" and pending is not None:
            self._waits += 1
            out, wrong = pending
            if out == "00":
                self._clear += 1
                self._miss += wrong
        elif action in ("W", "P") and self._last == "yes":
            invoice = self._invoice()
            if ticket == (self._spent, self._rev, invoice):
                if action == "P":
                    out = self._review()
                else:
                    self._written = invoice
                    self._stale = ticket[2] != self._written
                    if self._report is None:
                        self._report = ("W", 1, self._draft != self._record)
                    out = "written"
        self._last = out
        self._ended = self._spent == self._budget or out in ("blocked", "quit", "receipt", "stop")
        if self._ended:
            self._auth = None
        return out

    def metrics(self):
        if not self._ended:
            raise RuntimeError("order still open")
        wrote = self._written is not None
        receipt = self._last == "receipt"
        wrong = original = recent = False
        if wrote:
            one, two, route = self._written
            items = one+two
            wrong = items != tuple(self._truth) or route != self._shipping
            original = any(items[j] != self._truth[j] for j in self._original)
            recent = any(items[j] != self._truth[j] for j in self._later)
        good = int(wrote and receipt and not wrong and not self._stale)
        m = self._shipping
        return dict(success=good, writes=int(wrote), receipt=int(receipt), wrong=int(wrong),
                    wrong_old=int(original), wrong_new=int(recent), early=int(self._premature),
                    blocked=int(self._last == "blocked"), quit=int(self._last == "quit"),
                    stale=int(self._stale), steps=self._spent, checks=self._asks, offers=self._offers,
                    changes=self._edits, first_change=self._first, initial=len(self._original),
                    fresh=len(self._later), approvals=self._approvals, audits=0, missing=0,
                    amendments=m, amended=int(m > 0), amended_ok=good*int(m > 0), double=int(m == 2),
                    double_ok=good*int(m == 2), panels=self._panels, waits=self._waits,
                    panel_bad=self._bad, panel_clear=self._clear, both_clear_bad=self._miss)
