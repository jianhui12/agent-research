"""双件套订单。存档错配可同时骗过询问与双审，实时控制器只接收公开答复。"""
from hashlib import shake_128


def _replace(row, index, value):
    return row[:index]+(value,)+row[index+1:]


class RelayWorld:
    """每位客户一个状态机。所有业务快照均不可变，允许在写前浅复制。"""
    def __init__(self, index, seed, fault, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("customer key")
        if type(budget) is not int or budget < 1:
            raise ValueError("budget")
        if type(fault) not in (int, float) or not 0 <= fault <= 1:
            raise ValueError("fault probability")
        # 一个客户一次生成。按各动作已发生次数寻址，改动某类动作不挪用其他通道的随机数。
        tag = f"dav-relay/paired/{seed}/{index}".encode("ascii")
        b = self._tape = shake_128(tag).digest(16+11*budget)
        swapped = int.from_bytes(b[:8], "big") < fault*(1 << 64)
        left = b[8] & 3
        right = left ^ (1+(b[9] & 1))
        self._hard = b[10] < 64
        self._target = (left, b[11] & 3, b[12] & 3, right, b[13] & 3, b[12] & 3)
        # 仅存档中两件商品的款式错位，目标订单在同键对照中保持一致。
        self._book = ((right,)+self._target[1:3]+(left,)+self._target[4:]
                      if swapped else self._target)
        self._draft = self._book
        for k, pos, threshold in ((14, 1, 208 if self._hard else 155),
                                  (15, 4, 136 if self._hard else 64)):
            if b[k] < threshold:
                self._draft = _replace(self._draft, pos, self._draft[pos] ^ 1)
        self._initial = sum(x != y for x, y in zip(self._target, self._draft))
        self._limit = budget
        self._time = self._ver = self._route = 0
        self._asked = self._offered = self._grants = self._changed = self._first = 0
        self._reviews = self._late = self._bad = self._ok = self._missed = 0
        self._extra = self._early = self._done = self._stale = False
        self._ticket = self._pending = self._commit = self._status = None

    def view(self):
        return dict(values=self._draft+(self._route,), version=self._ver,
                    ticket=self._ticket is not None, left=self._limit-self._time,
                    written=self._commit is not None, done=self._done)

    def _ask(self):
        j = 16+3*self._asked
        self._asked += 1
        b = self._tape
        if b[j] < (8 if self._hard else 3):
            return "quit"
        if not self._extra and b[j+1] < (17 if self._hard else 6):
            # 新增一个跨两件商品的包装要求，一次答复同时更新两个位置。
            self._extra = True
            finish = self._target[2] ^ 2
            self._target = self._target[:2]+(finish,)+self._target[3:5]+(finish,)
            self._book = self._book[:2]+(finish,)+self._book[3:5]+(finish,)
        if self._draft == self._book or b[j+2] >= (193 if self._hard else 241):
            return "clear"
        if self._draft[1] != self._book[1]:
            self._draft = _replace(self._draft, 1, self._book[1])
            cause = 1
        elif self._draft[4] != self._book[4]:
            self._draft = _replace(self._draft, 4, self._book[4])
            cause = 1
        else:
            self._draft = self._book
            cause = 2
        self._first = self._first or cause
        self._ver += 1
        self._changed += 1
        return "change"

    def _approve(self):
        j = 16+3*self._limit+2*self._offered
        self._offered += 1
        if self._tape[j] < (7 if self._hard else 3):
            return "quit"
        if self._route < 2 and self._tape[j+1] < (53 if self._hard else 23):
            self._route += 1
            self._ver += 1
            return "amend"
        self._grants += 1
        self._early |= self._draft != self._target
        self._ticket = (self._time+1, self._ver, self._draft, self._route)
        return "yes"

    def _review(self):
        j = 16+5*self._limit+6*self._reviews
        self._reviews += 1
        self._bad += self._draft != self._target
        b = self._tape
        # 两名审计者各侧重一件商品。包装问题同时落在二人的检查范围内。
        a = self._draft[1:3] != self._book[1:3]
        c = self._draft[4:] != self._book[4:]
        shared = b[j] < (17 if self._hard else 4)
        u = 6 if shared or not (a or c) else (237 if a else 146)
        v = 8 if shared or not (a or c) else (232 if c else 122)
        first = "?" if b[j+1] < 10 else ("1" if b[j+2] < u else "0")
        second = "?" if b[j+3] < 14 else ("1" if b[j+4] < v else "0")
        # 同一条拥堵链路，可延迟第一、第二或同时延迟两票。
        delay = b[j+5]
        now = ("?" if delay < 46 else first)+("?" if 26 <= delay < 61 else second)
        if "?" in now:
            self._pending = first+second
        return now

    def step(self, action):
        if self._done:
            return "blocked"
        self._time += 1
        grant, late = self._ticket, self._pending
        self._ticket = self._pending = None
        result = "blocked"
        if action == "S":
            result = "stop"
        elif self._commit is not None:
            if action == "R":
                result = "receipt"
        elif action == "T":
            result = self._ask()
        elif action == "A" and grant is None:
            result = self._approve()
        elif action == "L" and late is not None:
            self._late += 1
            result = late
        elif action in ("P", "W") and grant == (self._time, self._ver, self._draft, self._route):
            if action == "P":
                result = self._review()
            else:
                self._commit = (self._ver, self._draft, self._route)
                self._stale = self._commit != grant[1:]
                result = "written"
        if result == "00":
            self._ok += 1
            self._missed += self._draft != self._target
        self._status = result
        self._done = self._time >= self._limit or result in ("blocked", "quit", "receipt", "stop")
        if self._done:
            self._ticket = None
        return result

    def metrics(self):
        if not self._done:
            raise RuntimeError("unfinished order")
        wrote = self._commit is not None
        receipt = self._status == "receipt"
        old = fresh = wrong = False
        if wrote:
            _, goods, delivery = self._commit
            old = goods[:2] != self._target[:2] or goods[3:5] != self._target[3:5]
            fresh = goods[2] != self._target[2] or goods[5] != self._target[5]
            wrong = old or fresh or delivery != self._route
        success = int(wrote and receipt and not wrong and not self._stale)
        return dict(success=success, writes=int(wrote), receipt=int(receipt), wrong=int(wrong),
                    wrong_old=int(old), wrong_new=int(fresh), early=int(self._early),
                    blocked=int(self._status == "blocked"), quit=int(self._status == "quit"),
                    stale=int(self._stale), steps=self._time, checks=self._asked,
                    offers=self._offered, changes=self._changed, first_change=self._first,
                    initial=self._initial, fresh=int(self._extra), approvals=self._grants,
                    audits=0, missing=0, amendments=self._route, amended=int(self._route > 0),
                    amended_ok=success*int(self._route > 0), double=int(self._route == 2),
                    double_ok=success*int(self._route == 2), panels=self._reviews, waits=self._late,
                    panel_bad=self._bad, panel_clear=self._ok, both_clear_bad=self._missed)
