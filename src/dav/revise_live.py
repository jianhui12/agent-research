"""审批触发新的配送要求。原始商品更正仍沿用 World 的隐藏队列。"""
from hashlib import shake_128

from .revise_world import World


class MovingWorld(World):
    """第七个属性仅在用户作出新决定时更新，最多出现两次新决定。"""

    def __init__(self, index, seed, model, band, budget, rate):
        if not 0 <= rate <= 1:
            raise ValueError("amendment rate must lie in [0,1]")
        super().__init__(index, seed, model, band, budget)
        self._rate = rate
        self._amendments = 0
        self._values += (0,)
        self._goal += (0,)

    def view(self):
        public = super().view()
        public["version"] += self._amendments
        return public

    def _transition(self, action, ticket):
        if action == "W":
            # 先核对完整公开版本，再以父类队列索引执行原有票据和快照检查。
            version = self._version + self._amendments
            if ticket != (self._left+1, version, self._values):
                return "blocked"
            ticket = (ticket[0], self._version, ticket[2])
        event = super()._transition(action, ticket)
        if event != "yes":
            return event

        # 父类已经按本次批准时的目标记录 approvals 和 early。
        # 只有实际获批才可能产生新目标，不在开局预写配送要求。
        if self._amendments < 2:
            key = self._key + f"amend/{self._approvals}".encode("ascii")
            u = (int.from_bytes(shake_128(key).digest(8), "big") >> 11)/(1 << 53)
            if u < self._rate:
                self._amendments += 1
                self._values = self._values[:6] + (self._amendments,)
                self._goal = self._goal[:6] + (self._amendments,)
                self._ticket = self._approval = None
                return "amend"
        self._ticket = (self._left, self._version+self._amendments, self._values)
        return "yes"

    def metrics(self):
        out = super().metrics()
        count = self._amendments
        out.update(amendments=count, amended=int(count > 0), double=int(count == 2),
                   amended_ok=int(count > 0)*out["success"],
                   double_ok=int(count == 2)*out["success"])
        return out
