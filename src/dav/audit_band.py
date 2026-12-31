"""对未抽查的直接写入构造时间一致残差区间，不读取写入真值。"""
from math import log, log1p, expm1
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import json
from random import Random

from .audit_calibrate import Calibrated, Residual
from .audit_hold import BASE, N, REPS, design, SCENES
from .audit_run import laws, play
from .audit_world import World


def log_factor(p, y, m, theta):
    if not .08 <= p <= 1 or not 0 <= m <= 1 or y not in (0, 1) or abs(theta) > .075:
        raise ValueError("unsupported tilt")
    return log1p(-((1-p)/p)*expm1(theta*(y-m)))


class Band:
    def __init__(self, delta=.05, levels=8):
        if not 0 < delta < 1 or not 1 <= levels <= 16:
            raise ValueError("grid")
        self.grid = [(sign*.075/2**j, log(2*(j+1)*(j+2)/delta))
                     for j in range(levels) for sign in (1, -1)]
        self.logs = [0.]*len(self.grid)
        self.direct = self.n = self.pred = self.lo = self.hi = 0
        self.left = -float("inf")
        self.right = float("inf")

    def update(self, forecast, p, event):
        if not .08 <= p <= 1 or not 0 <= forecast <= 1:
            raise ValueError("no support")
        if event == "written":
            if p >= 1.:
                raise ValueError("certain inspection")
            self.direct += 1
            self.pred += forecast
        elif event in ("clean", "old", "both", "new", "missing"):
            lower, upper = -float("inf"), float("inf")
            for i, (t, cut) in enumerate(self.grid):
                self.logs[i] += log_factor(p, int(event != "clean"), forecast, t)
                x = (cut-self.logs[i])/t
                if t > 0:
                    upper = min(upper, x)
                else:
                    lower = max(lower, x)
            self.left, self.right = lower, upper
        else:
            raise ValueError("not an audit result")
        self.n += 1
        self.lo = max(-self.pred, self.left)
        self.hi = min(self.direct-self.pred, self.right)
        return self.lo, self.hi


def replay(job):
    j, k, ref = job
    case, seed, cap, _ = design("main", j, k)
    lay = Random(5071*seed+39)
    x, y = laws(case, seed)
    split = int(lay.uniform(.24, .36)*N)
    end = int(.68*N) if case in ("back", "zero") else N
    a = Calibrated(BASE, N, cap, Random(19*seed+223).random)
    cs = Band()
    bad = success = wrong = steps = limited = audits = 0
    cross = empty = False
    for i in range(N):
        env = World(i, seed, y if split <= i < end else x, lay.randint(8, 12))
        r = play(a, env)
        success += r["success"]
        wrong += r["wrong"]
        steps += r["steps"]
        audits += r["audits"]
        limited += r["success"]*(steps <= 6*N and wrong <= N//40)
        if a.ticketed and a.ticketed[1] > 0:
            m, p, event = a.ticketed
            lo, hi = cs.update(m, p, event)
            bad += r["wrong"]*(event == "written")
            cross |= not (lo-1e-8 <= bad-cs.pred <= hi+1e-8)
            empty |= lo > hi+1e-8
    actual = [success, wrong, steps, limited, audits, cs.direct, bad, round(cs.pred, 6)]
    if actual != ref:
        raise RuntimeError("frozen path changed")
    coarse = Residual(BASE.eta).width(cs.n)
    return [cs.n, cs.direct, bad, round(cs.pred, 6), round(cs.lo, 6),
            round(cs.hi, 6), round(coarse, 6), int(cross), int(empty)]


def main():
    path = Path(__file__).resolve().parents[2]/"docs"/"audit"/"main70.json"
    source = json.loads(path.read_text(encoding="utf-8"))["cells"]
    jobs = [(j, k, source[scene]["dav"]["records"][k])
            for j, scene in enumerate(SCENES) for k in range(REPS)]
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(replay, jobs))
    print(json.dumps(dict(keys=("eligible", "direct", "wrong", "pred", "lo", "hi",
                                "coarse", "cross", "empty"), rows=rows), separators=(",", ":")))


if __name__ == "__main__":
    main()
