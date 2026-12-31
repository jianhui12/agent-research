"""双人核查与延迟回溯。策略只能获得 view() 和 step() 的结果。"""
from dataclasses import dataclass

from .audit_world import Law as _CustomerLaw, World as _Customer, _prob


@dataclass(frozen=True)
class Law:
    old: tuple = (.25, .30, .30, .15)
    sensitivity: tuple = (.85,)
    fresh: float = .1
    quit: float = .025
    amend: float = .15
    detect: tuple = (.90, .82)
    false: tuple = (.04, .05)
    blind: float = .05
    dropout: tuple = (.04, .07)
    slow: tuple = (.20, .15)
    delay: int = 16
    lost: float = .01
    hide: float = .0
    false_gold: float = .0
    more_lost: float = .0

    def __post_init__(self):
        customer = _CustomerLaw(self.old, self.sensitivity, self.fresh, self.quit, self.amend)
        object.__setattr__(self, "old", customer.old)
        object.__setattr__(self, "sensitivity", customer.sensitivity)
        object.__setattr__(self, "_customer", customer)
        for name in ("detect", "false", "dropout", "slow"):
            try:
                pair = tuple(getattr(self, name))
            except TypeError as exc:
                raise ValueError(name) from exc
            if len(pair) != 2 or not all(map(_prob, pair)):
                raise ValueError(name)
            object.__setattr__(self, name, pair)
        for name in ("blind", "lost", "hide", "false_gold", "more_lost"):
            if not _prob(getattr(self, name)):
                raise ValueError(name)
        if self.lost+self.more_lost > 1 or type(self.delay) is not int or self.delay < 1:
            raise ValueError("invalid reference loss or delay")


class World(_Customer):
    def __init__(self, index, seed, law, budget):
        if not isinstance(law, Law):
            raise ValueError("panel law required")
        super().__init__(index, seed, law._customer, budget)
        self._panel_law = law
        self._panels = self._waits = self._bad = self._clear = self._bad_clear = 0
        self._snapshot_bad = self._later = None

    def _transition(self, op, ticket):
        later, self._later = self._later, None
        if op in ("I", "V"):
            return "blocked"
        if op == "P":
            if self._last != "yes" or ticket != (self._steps, self._version, self._draft):
                return "blocked"
            return self._panel()
        if op == "L":
            if later is None:
                return "blocked"
            self._waits += 1
            return self._report(later)
        if op == "T":
            # 即使新目标没有显露，也不可再用上次 P 指代本轮商品事实。
            self._snapshot_bad = None
        return super()._transition(op, ticket)

    def _panel(self):
        self._panels += 1
        self._snapshot_bad = bad = self._draft[:6] != tuple(self._goal[:6])
        self._bad += bad
        law = self._panel_law
        common, late0, late1, _ = self._draw("panel-timing", self._panels)
        vote0, vote1, drop0, drop1 = self._draw("panel-votes", self._panels)
        blind = bad and common < law.blind
        rates = law.detect if bad else law.false
        now, final = "", ""
        for j, (vote, drop, late) in enumerate(((vote0, drop0, late0), (vote1, drop1, late1))):
            answer = "1" if not blind and vote < rates[j] else "0"
            if drop < law.dropout[j]:
                answer = "?"
            final += answer
            now += "?" if late < law.slow[j] else answer
        if "?" in now:
            self._later = final
        return self._report(now)

    def _report(self, result):
        # 一个 P 只有在初答含问号时才有 L，所以 00 最多计入一次。
        if result == "00":
            self._clear += 1
            self._bad_clear += self._snapshot_bad
        return result

    def reference(self):
        """仅供实验器抽样。按最近一次 P 的商品快照确定结果，读取不推进时钟。"""
        bad = self._snapshot_bad
        if bad is None:
            raise RuntimeError("no current panel snapshot")
        law = self._panel_law
        time, lost, flip, _ = self._draw("panel-reference", self._panels)
        lag = 1+int(time*law.delay)
        if lost < law.lost + (law.more_lost if bad else 0.):
            return lag, "missing"
        observed_bad = flip >= law.hide if bad else flip < law.false_gold
        return lag, "bad" if observed_bad else "clean"

    def metrics(self):
        out = super().metrics()
        out.update(panels=self._panels, waits=self._waits, panel_bad=self._bad,
                   panel_clear=self._clear, both_clear_bad=self._bad_clear)
        return out
