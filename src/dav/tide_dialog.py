"""中文双件订单。语句经受限解析器进入候选，隐藏需求只参与用户行为和评分。"""
from functools import lru_cache
from hashlib import shake_128
import re


STYLE = ("银杏", "青竹", "山茶", "雾松")
SIZE = ("小号", "中号", "大号", "加大号")
PACK = ("纸盒", "布袋", "铁盒", "礼袋")
DEST = ("原址", "北门", "前台")
_ITEM = r"([甲乙])(?:选|要)(银杏|青竹|山茶|雾松)款(小号|中号|大号|加大号)?"
_ORDER = re.compile(_ITEM + r"[，、]" + _ITEM + r"，(?:统一装|两件都用)(纸盒|布袋|铁盒|礼袋)。")
_EDIT = re.compile(r"([甲乙])换成(小号|中号|大号|加大号)，([甲乙])不变。")
_EXCEPT = re.compile(r"([甲乙])照旧，只把([甲乙])改成(小号|中号|大号|加大号)。")
_BOTH = re.compile(r"临时改一下，两个都装(纸盒|布袋|铁盒|礼袋)。")
_ROUTE = re.compile(r"改送(北门|前台)，再问我一次。")


@lru_cache(maxsize=8192)
def parse_order(text):
    """返回按甲乙而非提及次序排列的六元组。未给尺寸先报价中号。"""
    m = _ORDER.fullmatch(text)
    if m is None or m[1] == m[4]:
        return None
    box = PACK.index(m[7])
    a = (STYLE.index(m[2]), SIZE.index(m[3] or "中号"), box)
    b = (STYLE.index(m[5]), SIZE.index(m[6] or "中号"), box)
    return a+b if m[1] == "甲" else b+a


@lru_cache(maxsize=128)
def parse_edit(text):
    """返回要同步修改的位置及新值。冲突与未识别均拒绝。"""
    m = _EDIT.fullmatch(text)
    if m and m[1] != m[3]:
        return ((1 if m[1] == "甲" else 4),), SIZE.index(m[2])
    m = _EXCEPT.fullmatch(text)
    if m and m[1] != m[2]:
        return ((1 if m[2] == "甲" else 4),), SIZE.index(m[3])
    m = _BOTH.fullmatch(text)
    if m:
        return (2, 5), PACK.index(m[1])
    return None


def parse_consent(text, version):
    if text == f"同意第{version}版。":
        return "yes", None
    m = _ROUTE.fullmatch(text)
    if m:
        return "amend", DEST.index(m[1])
    return "quit", None


def _request(goods, reverse, omit_a, omit_b):
    a, u, pack, b, v, _ = goods
    first = "甲选"+STYLE[a]+"款"+("" if omit_a else SIZE[u])
    second = "乙要"+STYLE[b]+"款"+("" if omit_b else SIZE[v])
    pair = second+"、"+first+"，两件都用" if reverse else first+"，"+second+"，统一装"
    return pair+PACK[pack]+"。"


class DialogWorld:
    """记录最后一条客户原话。交付给决策器的接口仍是 view 和 step。"""
    def __init__(self, index, seed, fault, budget):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("customer key")
        if type(budget) is not int or budget < 1:
            raise ValueError("budget")
        if type(fault) not in (int, float) or not 0 <= fault <= 1:
            raise ValueError("fault")
        raw = f"dav-tide/dialog/{seed}/{index}".encode("ascii")
        b = self._draws = shake_128(raw).digest(20+13*budget)
        swapped = int.from_bytes(b[:8], "big") < fault*(1 << 64)
        x, delta = b[8]&3, 1+(b[9]&1)
        y, pack = x ^ delta, b[10]&3
        self._truth = (x, b[11]&3, pack, y, b[12]&3, pack)
        self._source = ((y,)+self._truth[1:3]+(x,)+self._truth[4:] if swapped else self._truth)
        self._complex = b[13] < 72
        self._reverse = bool(b[14]&1)
        text = _request(self._source, self._reverse, b[15] < (235 if self._complex else 190),
                        b[16] < (180 if self._complex else 88))
        # 低频口语化包装超出首轮解析器语法，必须追问后才有可授权候选。
        self.last_text = text[:-3]+"个"+text[-3:] if b[17] < 9 else text
        parsed = parse_order(self.last_text)
        self._repeat = parsed is None
        self._items = (-1,)*6 if self._repeat else parsed
        self._initial = sum(a != t for a, t in zip(self._items, self._truth))
        self._missing = self._repeat
        self._miss = int(self._repeat)
        self._utterances = 1
        self._limit = budget
        self._turn = self._rev = self._address = 0
        self._asks = self._requests = self._approvals = self._edits = self._first = 0
        self._panels = self._delays = self._conflicts = self._passes = self._blind = 0
        self._new = self._early = self._done = False
        self._permit = self._late = self._order = self._status = None

    def view(self):
        return dict(values=self._items+(self._address,), version=self._rev,
                    left=self._limit-self._turn, ticket=self._permit is not None,
                    written=self._order is not None, done=self._done)

    def _clarify(self):
        b = self._draws
        k = 20+4*self._asks
        self._asks += 1
        self._utterances += 1
        if b[k] < (7 if self._complex else 2):
            self.last_text = "不买了。"
            return "quit"
        if self._repeat:
            self.last_text = _request(self._source, not self._reverse, False, False)
            self._items = parse_order(self.last_text)
            assert self._items is not None
            self._repeat = False
            cause = 1
        else:
            if not self._new and b[k+1] < (14 if self._complex else 7):
                self._new = True
                box = (self._truth[2]+1)%4
                self._truth = self._truth[:2]+(box,)+self._truth[3:5]+(box,)
                self._source = self._source[:2]+(box,)+self._source[3:5]+(box,)
            if self._items == self._source or b[k+2] >= (204 if self._complex else 242):
                self.last_text = "暂时没别的了。"
                return "clear"
            if self._items[1] != self._source[1] or self._items[4] != self._source[4]:
                i = 1 if self._items[1] != self._source[1] else 4
                who, other = "甲乙" if i == 1 else "乙甲"
                size = SIZE[self._source[i]]
                self.last_text = (f"{who}换成{size}，{other}不变。" if b[k+3]&1
                                  else f"{other}照旧，只把{who}改成{size}。")
                cause = 1
            else:
                self.last_text = f"临时改一下，两个都装{PACK[self._source[2]]}。"
                cause = 2
            edit = parse_edit(self.last_text)
            if edit is None:
                self._miss += 1
                return "quit"
            positions, value = edit
            parts = list(self._items)
            for i in positions:
                parts[i] = value
            self._items = tuple(parts)
        self._rev += 1
        self._first = self._first or cause
        self._edits += 1
        return "change"

    def _consent(self):
        k = 20+4*self._limit+3*self._requests
        self._requests += 1
        self._utterances += 1
        b = self._draws
        if self._repeat or b[k] < (8 if self._complex else 3):
            self.last_text = "先停一下。"
        elif self._address < 2 and b[k+1] < (49 if self._complex else 26):
            self.last_text = f"改送{DEST[self._address+1]}，再问我一次。"
        elif b[k+2] < 2:
            self.last_text = "就刚才那样办吧。"
            self._miss += 1
        else:
            self.last_text = f"同意第{self._rev}版。"
        ans, route = parse_consent(self.last_text, self._rev)
        if ans == "amend":
            self._address = route
            self._rev += 1
        elif ans == "yes":
            self._approvals += 1
            self._early |= self._items != self._truth
            self._permit = (self._turn+1, self._rev, self._items, self._address)
        return ans

    def _inspect(self):
        k = 20+7*self._limit+6*self._panels
        self._panels += 1
        b = self._draws
        self._conflicts += self._items != self._truth
        a = self._items[:3] != self._source[:3]
        c = self._items[3:] != self._source[3:]
        if b[k] < (16 if self._complex else 5):
            a = c = False
        u = 235 if a else 114 if c else 6
        v = 240 if c else 138 if a else 7
        first = "?" if b[k+1] < 9 else "1" if b[k+2] < u else "0"
        second = "?" if b[k+3] < 12 else "1" if b[k+4] < v else "0"
        route = b[k+5]
        reply = ("?" if route < 42 else first)+("?" if 18 <= route < 60 else second)
        if "?" in reply:
            self._late = first+second
        return reply

    def step(self, action):
        if self._done:
            return "blocked"
        self._turn += 1
        previous, late = self._permit, self._late
        self._permit = self._late = None
        ans = "blocked"
        if action == "S":
            ans = "stop"
        elif self._order is not None:
            if action == "R":
                ans = "receipt"
        elif action == "T":
            ans = self._clarify()
        elif action == "A" and previous is None:
            ans = self._consent()
        elif action == "L" and late is not None:
            self._delays += 1
            ans = late
        elif action in ("P", "W") and previous == (self._turn, self._rev, self._items, self._address):
            if action == "P":
                ans = self._inspect()
            else:
                self._order = previous[1:]
                ans = "written"
        if ans == "00":
            self._passes += 1
            self._blind += self._items != self._truth
        self._status = ans
        self._done = self._turn >= self._limit or ans in ("blocked", "stop", "quit", "receipt")
        if self._done:
            self._permit = None
        return ans

    def metrics(self):
        if not self._done:
            raise RuntimeError("unfinished")
        writes = int(self._order is not None)
        receipt = int(self._status == "receipt")
        old = new = wrong = stale = False
        if writes:
            _, goods, route = self._order
            old = goods[:2] != self._truth[:2] or goods[3:5] != self._truth[3:5]
            new = goods[2] != self._truth[2] or goods[5] != self._truth[5]
            stale = self._order != (self._rev, self._items, self._address)
            wrong = old or new or route != self._address
        ok = int(writes and receipt and not wrong and not stale)
        return dict(success=ok, writes=writes, receipt=receipt, wrong=int(wrong),
                    wrong_old=int(old), wrong_new=int(new), early=int(self._early),
                    stale=int(stale), blocked=int(self._status == "blocked"), quit=int(self._status == "quit"),
                    steps=self._turn, checks=self._asks, offers=self._requests, changes=self._edits,
                    initial=self._initial, first_change=self._first, fresh=int(self._new),
                    approvals=self._approvals, audits=0, missing=0, amendments=self._address,
                    amended=int(self._address > 0), amended_ok=ok*int(self._address > 0),
                    double=int(self._address == 2), double_ok=ok*int(self._address == 2),
                    panels=self._panels, waits=self._delays, panel_bad=self._conflicts,
                    panel_clear=self._passes, both_clear_bad=self._blind,
                    parse_miss=self._miss, utterances=self._utterances,
                    repeated=int(self._missing and not self._repeat))
