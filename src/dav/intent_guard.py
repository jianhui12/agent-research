"""探索结束后单独验证的修订守卫，不改变 ic31 或 ic32 的实验策略。"""
import re
from .intent_policy import revision
from .intent_repair import Repair
from .op_policy import say, records, WRITES


def withdrawal(text):
    s = text.strip().lower().replace("’", "'")
    return ("###stop###" in s or re.fullmatch(
        r"(?:no|nope|no thanks|no thank you|cancel|stop|never mind|nevermind)[.! ]*", s)
        or re.search(r"\b(?:stop|hold off|never mind|nevermind|withdraw|do not proceed|"
                     r"don't proceed|don't submit|do not submit|forget it)\b", s))


def adjacent(h, t):
    return bool(t and len(h) == t["index"] + 2 and tuple(h[-2]) == ("agent", t["ask"])
                and h[-1][0] == "customer")


class Guard(Repair):
    def memory(self):
        return super().memory() + [self.exposures(), sorted(self.sent)]

    def exposures(self):
        return sum(x["kind"] in ("disclose", "redisclose") for x in self.trace)

    def duplicate(self, h, a):
        if self.exposures() >= 6:
            return True
        if not super().duplicate(h, a):
            return False
        old = self.expired
        # 只允许在未执行的修订链内显式改回付款方式。仍须重新披露。
        return not (adjacent(h, old) and revision(h, old) == a and not any(
            b["name"] in WRITES and b["kwargs"].get("order_id") == a["kwargs"].get("order_id")
            for b, _ in records(h)))

    def run(self, h, left):
        if self.paused:
            return self.pause()
        if h[-1][0] == "customer" and withdrawal(h[-1][1]):
            if self.ticket:
                self.note("invalidated", index=len(h))
            self.ticket = self.pending = self.expired = None
            self.note("withdrawn", index=len(h))
            return self.pause()
        if self.ticket and not adjacent(h, self.ticket):
            self.ticket = self.pending = self.expired = None
            self.note("nonadjacent", index=len(h))
            return self.pause()
        if not self.ticket and self.expired and not adjacent(h, self.expired) and revision(h, self.expired):
            # 隔轮支付指令不能直接作用在旧商品上。要求重述交易边界。
            self.pending = self.expired = None
            self.note("stale_patch_refused", index=len(h))
            return say("Please restate the order, all items and payment method for your revised request. "
                       "I have not submitted that change.")
        return super().run(h, left)
