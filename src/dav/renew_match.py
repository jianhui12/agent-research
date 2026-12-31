"""把各策略接管前的成交和抽中历史配平。"""
from hashlib import sha256
from math import log
from .renew_bound import Certificate, L
from .renew_branch import Branch


class Reserve:
    def __init__(self):
        super().__init__()
        self.bill = -log(.03)-L  # 初值低于 1，增权始终只使用 .03

    def settle(self, plan, hits):
        super().settle(plan, hits)
        self.upper = min(self.upper, self.n-self.known+self.bad)


class Linear(Reserve, Certificate):
    pass


class Split(Reserve, Branch):
    pass


def digest(archive):
    history = repr((archive.rows, sorted(archive.seen), archive.event))
    return int.from_bytes(sha256(history.encode("ascii")).digest()[:12], "big")
