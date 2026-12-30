"""仅用独立的公开 V 结果缩小渠道集合，不向代理提供实际场景与客户隐状态。"""
from collections import Counter
import json
from math import ceil, nextafter

from .commit_risk import upper
from .revise_bench import draw, interval, lottery, pair, play
from .revise_envelope import FAMILIES, LEVELS, exact
from .revise_game import robust
from .revise_graph import Graph
from .revise_model import BUDGETS
from .revise_world import World

FAMILY = ((("base", "flip"), .215, .36), (("quiet",), .045, .45),
          (("drift",), .15, .76))
PILOTS, TEST = 2048, 1024
ALPHA = .05/(16*4)
PSEED, TSEED = 115801, 115901
ALL = tuple((s, 1.) for s in FAMILIES)


def ci(k, n):
    lo = nextafter(1.-upper(n-k, n, ALPHA), 0.)
    return max(0., lo), min(1., nextafter(upper(k, n, ALPHA), 1.))


def infer(public):
    n, quit_count, edits = (public[k] for k in ("n", "quit", "change"))
    loss = ci(quit_count, n)
    change = ci(edits, n-quit_count)
    guards = []
    for models, leave, active in FAMILY:
        if not loss[0] <= leave <= loss[1]:
            continue
        low = max(0., (.93-change[1]/active)/.47)
        high = min(1., (.93-change[0]/active)/.47)
        if low > high+1e-12:
            continue
        # 只向上取整，阈值附近多留一个浮点方向的余量。
        cap = min(1., max(0., ceil((high+1e-12)*10)/10))
        guards.extend((s, cap) for s in models)
    return tuple(guards) or ALL, dict(loss=loss, change=change, fallback=not guards)


def compile_plan(guards):
    bank = {(h, b): Graph(h, b, extra_guards=guards) for h in BUDGETS for b in (0, 1)}
    return robust(bank, models=tuple(range(3, 3+len(guards))))


def gather(model, seed, reference, n):
    # 记录器仅导出人数、退出及更正次数。反事实对照在另一个实例运行。
    visible, base = Counter(n=0, quit=0, change=0), Counter()
    for i in range(n):
        band = int(lottery(seed, i) < .5)
        h = BUDGETS[i % 3]
        args = i, seed, model, band, h
        env = World(*args)
        reply = env.step("V")
        visible["n"] += 1
        if reply in ("quit", "change"):
            visible[reply] += 1
        if not env.view()["done"]:
            env.step("S")
        # 基准策略的随机键与抽取公开线索的随机键独立。
        t = draw(reference, (h, band), lottery(seed+10000, i))
        rival = play(World(*args), t)
        base.update({k: rival[k] for k in ("success", "wrong", "writes", "n")})
    return visible, base


def evaluate_batch(model, policies, seed, n):
    fields = ("n", "success", "wrong", "writes", "early", "verified", "multi",
              "multi_ok", "checks", "quit", "stale", "blocked")
    records = {a: Counter() for a in policies}
    paired = []
    for j, h in enumerate(BUDGETS):
        for b in (0, 1):
            cell = Counter()
            for i in range(n):
                idx = (2*j+b)*n+i
                u = lottery(seed, idx)
                scores = {}
                for a, sol in policies.items():
                    m = play(World(idx, seed, model, b, h), draw(sol, (h, b), u))
                    records[a].update({k: m[k] for k in fields})
                    scores[a] = m["success"]
                cell.update(pair(scores["v58"], scores["fixed"]))
            paired.append(cell)
    return records, paired


def run():
    # 显式全范围政策与 v57 等价，按命题三省去名义端点的重复约束。
    cache = {ALL: compile_plan(ALL)}
    fixed = cache[ALL]
    public, test, comparisons = {}, {}, []
    for i, family in enumerate(FAMILIES):
        rows = {}
        for j, theta in enumerate(LEVELS):
            model, batch = (family, theta), 4*i+j
            visible, reference = gather(model, PSEED+batch, fixed, PILOTS)
            guards, diagnosis = infer(visible)
            if guards not in cache:
                cache[guards] = compile_plan(guards)
            if not j:
                stale = cache[guards]
            policies = dict(v58=cache[guards], fixed=fixed, stale=stale)
            # 实验标签不送入 infer 或 compile_plan。策略完全冻结后才核对真模型。
            truth = exact({"adaptive": policies["v58"], "old": stale, "control": fixed}, model)
            covered = any(f == family and z >= theta for f, z in guards)
            if covered and (truth["adaptive"]["max_write"] > .10+1e-10 or
                            truth["adaptive"]["max_approval"] > .20+1e-10):
                raise RuntimeError("confidence set did not imply safety")
            results, pairs = evaluate_batch(model, policies, TSEED+batch, TEST)
            comparisons.extend(pairs)
            public[str(batch)] = dict(seed=PSEED+batch, eligible=guards,
                                      observed=visible, ranges=diagnosis,
                                      pilot_reference=reference, covered=covered)
            rows[str(theta)] = dict(seed=TSEED+batch, arms=results, exact=truth,
                                    paired=interval(pairs))
        test[family] = rows
    return dict(pilots=public, results=test, main=interval(comparisons),
                distinct_policies=len(cache), per_group=TEST, alpha=ALPHA)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
