"""接管时刻已知，真实恢复时刻不可见。旧单增权与当前渠道检验分别把关。"""
from random import Random
from .renew_tail import Filter

SCENES = ("fixed_now", "hidden_fix", "no_fix")
ARMS = ("split", "streak", "watch", "cautious_reset")
TRANSFER = 4096


def repaired(scene, seed, n):
    """仅供环境生成和事后评分。"""
    if scene == "fixed_now":
        return TRANSFER
    if scene == "no_fix":
        return n
    if scene != "hidden_fix":
        raise ValueError("scene")
    return TRANSFER + Random(f"DAV90/repair/{seed}").randint(1024, 8192)


class Watch(Filter):
    """第一轮隔离期间累计可能的修复起点。后续沿用 v84。"""
    def __init__(self, quota, streak=False):
        super().__init__()
        if quota < 2:
            raise ValueError("quota")
        self.m = quota
        self.streak = streak
        self.monitoring = self.locked = True
        self.j = self.next = self.active = 0
        self.evidence = 1.

    def probe(self, tick, hit):
        if not self.monitoring:
            return super().probe(tick, hit)
        if self.j >= self.m or hit not in (0, 1):
            raise ValueError("probe")
        self.j += 1
        self.clean = 0 if hit else self.clean+1
        weight = .5 if self.j == 1 else .5/(self.m-1)
        self.active = (self.active+weight)*(.018/.30 if hit else .982/.70)
        self.evidence = self.active+.5*(self.m-self.j)/(self.m-1)
        self.next = tick+24
        ready = self.clean >= 14 if self.streak else self.evidence >= 20.
        if ready:
            self.monitoring = self.locked = False
            self.clean = 0


def summarize(d):
    """先核对各臂在接管前的交易摘要，再按预定的整流口径重算。"""
    from .renew_stats import contrast
    j = d["fields"].index("signature")
    matches = 0
    ci = {}
    for scene in SCENES:
        for idx in range(len(d["seeds"][scene])):
            seen = {d["paired"][scene+"/"+a][idx][j] for a in ARMS}
            if len(seen) != 1 or 0 in seen:
                raise AssertionError("different inherited orders")
            matches += 1
        for a in ("split", "streak", "cautious_reset"):
            for field in ("success", "premature"):
                scale = d["n"] if field == "premature" else 1
                ci[scene+"/"+a+"/"+field] = contrast(d, [scene], "watch", a, field, scale=scale)
    return dict(matched=matches, ci=ci)


if __name__ == "__main__":
    import json
    from .renew_run import run
    d = run(SCENES, ARMS, 390100, 32)
    d.update(summarize(d))
    print(json.dumps(d, sort_keys=True, separators=(",", ":")))
