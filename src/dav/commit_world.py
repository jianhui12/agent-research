"""双商品、一次隐藏修订的独立离散交互环境。只把 view() 的返回值交给策略。"""

from hashlib import blake2b


class World:
    """每个实例只运行一条轨迹。不同策略可用相同参数重新实例化。"""

    def __init__(self, index: int, seed: int, regime: str, horizon: int):
        if type(index) is not int or index < 0 or type(seed) is not int:
            raise ValueError("index 必须为非负整数，seed 必须为整数")
        if regime not in ("standard", "rush", "acquiescent", "shift"):
            raise ValueError("未知生成条件")
        if type(horizon) is not int or horizon not in (4, 6, 8):
            raise ValueError("horizon 必须为 4、6 或 8")

        self._prefix = f"dav-world-50/{seed}/{index}/".encode("ascii")
        self._risk = r = int(3 * self._draw("risk"))
        # 两个不公开的客户级因子。固定在整段轨迹中，重问时不重抽。
        uncertainty = self._draw("uncertainty")
        impatience = self._draw("impatience")
        band = 2 - r if regime == "shift" else r
        p_hidden = (0.08, 0.30, 0.58)[band] + 0.12 * (uncertainty - 0.5)
        self._hidden = self._draw("hidden") < p_hidden

        self._draft = tuple(int(3 * self._draw("spec", 0, j)) for j in range(6))
        goal = list(self._draft)
        if self._hidden:
            j = int(6 * self._draw("slot"))
            goal[j] = (goal[j] + 1 + int(2 * self._draw("delta"))) % 3
        self._goal = tuple(goal)
        p_missing = 0.055 + 0.045 * r + 0.08 * uncertainty
        self._values = tuple(
            None if self._draw("missing", 0, j) < p_missing else v
            for j, v in enumerate(self._draft)
        )
        self._n_missing = self._values.count(None)

        # 客户参数按固定生成式确定。这里不导入任何策略或预测器。
        abandon = 0.012 + 0.012 * r + 0.078 * impatience
        pressure = 2.8 if regime == "rush" else 1.0
        self._quit_prob = {
            "fill": pressure * abandon,
            "probe": pressure * (abandon + 0.05),
            "offer": pressure * (abandon + 0.02),
        }
        self._answer_prob = {
            "fill": 0.985 - 0.035 * r - 0.11 * impatience,
            "probe": 0.67 - 0.06 * r - 0.15 * impatience,
        }
        self._disclose_prob = {
            "probe": 0.94 - 0.055 * r - 0.20 * impatience,
            "offer": (0.50 - 0.055 * r - 0.32 * impatience)
            * (0.20 if regime == "acquiescent" else 1.0),
        }

        self._horizon = self._left = horizon
        self._counts = {"fill": 0, "probe": 0, "offer": 0}
        self._version = 0
        self._ticket = None
        self._last_event = None
        self._last_approval = None
        self._order = None
        self._approved = 0
        self._early = self._stale = self._done = False

    def _draw(self, channel: str, occurrence: int = 0, field: int = 0) -> float:
        """每一格独立寻址，跳过一个分支不移动其他响应的随机数。"""
        key = f"{channel}/{occurrence}/{field}".encode("ascii")
        digest = blake2b(self._prefix + key, digest_size=8).digest()
        return (int.from_bytes(digest, "big") >> 11) / (1 << 53)

    def view(self) -> dict:
        return dict(
            values=self._values, risk=self._risk, left=self._left,
            version=self._version, ticket=self._ticket is not None,
            written=self._order is not None, done=self._done,
        )

    def step(self, action: str) -> str:
        if self._done:
            return "blocked"
        self._left -= 1
        ticket, self._ticket = self._ticket, None
        event = self._transition(action, ticket)
        self._last_event = event
        self._done = self._left == 0 or event in ("blocked", "quit", "receipt", "stop")
        if self._done:
            self._ticket = None
        return event

    def _transition(self, action, ticket) -> str:
        if action == "stop":
            return "stop"
        if self._order is not None:
            return "receipt" if action == "receipt" else "blocked"
        if action == "write":
            if ticket != (self._left + 1, self._version, self._values):
                return "blocked"
            self._order = tuple(self._values)
            # 单独按上一条事件及发票时的整单快照审计实际写入。
            self._stale = (
                self._last_event != "approved"
                or self._last_approval != (self._version, self._order)
            )
            return "written"
        if action not in ("fill", "probe", "offer"):
            return "blocked"
        if action == "offer" and None in self._values:
            return "blocked"

        self._counts[action] += 1
        k = self._counts[action]
        category = "offer" if action == "offer" else "question"
        if self._draw("quit_" + category, k) < self._quit_prob[action]:
            return "quit"
        if action != "offer":
            old = self._values
            self._values = tuple(
                self._draft[j]
                if v is None and self._draw("answer", k, j) < self._answer_prob[action]
                else v
                for j, v in enumerate(old)
            )
            if action == "fill":
                return "filled" if old != self._values else "same"
            if None in self._values:
                return "same"
        if self._hidden and self._version == 0:
            if self._draw("disclose_" + action, k) < self._disclose_prob[action]:
                self._values = self._goal
                self._version += 1
                return "changed"
        if action == "probe":
            return "same"
        self._approved += 1
        self._early |= self._values != self._goal
        self._ticket = (self._left, self._version, self._values)
        self._last_approval = (self._version, self._values)
        return "approved"

    def metrics(self) -> dict:
        if not self._done:
            raise RuntimeError("仅可对已结束的轨迹判分")
        writes = self._order is not None
        wrong = writes and self._order != self._goal
        receipt = self._last_event == "receipt"
        return dict(
            success=int(writes and not wrong and receipt and not self._stale),
            wrong=int(wrong), writes=int(writes), stale=int(self._stale),
            hidden=int(self._hidden), missing=int(self._n_missing > 0),
            n_missing=self._n_missing, early=int(self._early), changed=self._version,
            approvals=self._approved, receipt=int(receipt),
            blocked=int(self._last_event == "blocked"),
            quit=int(self._last_event == "quit"), steps=self._horizon - self._left,
        )
