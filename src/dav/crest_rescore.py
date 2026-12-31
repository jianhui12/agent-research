"""由固定订单库和两批模型判决重建交易结果。无模型调用。"""
import json
from pathlib import Path
from random import Random
from .crest_orders import read, build


ROOT = Path(__file__).resolve().parents[2] / "docs" / "crest"
MODELS = {"gemma2:9b", "qwen3:8b"}
METHODS = ("direct", "veto", "fixed", "adaptive", "always", "bound", "expired")
TESTS = ("adaptive/fixed", "adaptive/direct", "always/direct",
         "bound/direct", "bound/always")
REPS = 4096
SEED = 912000


def customer(i, pos, size):
    """逐字段生成首选和最终签收选项，A 为个位，B 为高位。"""
    r = Random(f"crest113/customer/{i}")
    initial = r.choice(range(4))
    omitted = r.choice((0, 1))
    revised = r.choice((0, 1))
    final = [initial % 2, initial // 2]
    if r.choice((False, True)):
        final[revised] = 1 - final[revised]
    return initial, omitted, revised, tuple(final), size // 3 <= pos < (2 * size) // 3


def check_row(row):
    if len(row) != 7 or not all(type(x) is int for x in row):
        raise ValueError("invalid audit row")
    i, question, draft, proposal, actual, simple, second = row
    if i < 0 or any(x not in (-1, 0, 1) for x in (question, actual, simple)):
        raise ValueError("invalid judge value")
    if any(x not in range(-1, 4) for x in (draft, proposal, second)):
        raise ValueError("invalid menu")
    for j in range(1, 4):
        if row[j] == -1:
            if any(x != -1 for x in row[j + 1:]):
                raise ValueError("output after early exit")
            return j
    return 6


def database(box, db, task, final):
    """按目录属性值找到签收目标，逐个执行所有组合，与整库参考状态比较。"""
    order, payment, pair = task
    expected = []
    for k, (old, pid, _, attr, options, labels) in enumerate(pair):
        variants = db["products"][pid]["variants"]
        hits = [v for v in options if variants[v]["available"] and
                str(variants[v]["options"][attr]) == labels[final[k]]]
        assert len(hits) == 1 and hits[0] != old
        expected.extend(hits)

    def execute(replacements):
        call = {"order_id": order, "payment_method_id": payment,
                "item_ids": [entry[0] for entry in pair],
                "new_item_ids": list(replacements)}
        state, info = box.execute("retail", [("modify_pending_order_items", call)])
        assert not info["errors"]
        changed = state["orders"][order]
        assert changed["status"] == "pending (item modified)"
        ids = [it["item_id"] for it in changed["items"]]
        assert all(v in ids for v in replacements)
        return state

    goal = execute(expected)
    score = []
    for b in range(2):
        for a in range(2):
            after = execute([pair[0][4][a], pair[1][4][b]])
            score.append(int(after == goal))
    assert sum(score) == 1 and score.index(1) == final[0] + 2 * final[1]
    return tuple(score)


def gap_limit(negative):
    """首轮的剩余失配支出为 .005 - 1/256 = 7/6400。"""
    if not negative:
        return 8
    length = 1
    while 7 * 2**length < 6400 * negative * (negative + 1):
        length += 1
    return length


def replay(records, method, uniforms):
    """records 按生成顺序排列，每行包含日志、用户签收信息和数据库真值表。"""
    if method not in (*METHODS, "quiet"):
        raise ValueError("method")
    n = len(records)
    quota = n // 2
    first = neg = streak = 0
    threshold = gap_limit(0)
    selected, paid = [], []
    for j, (row, customer_info, table) in enumerate(records):
        _, _, _, code, y, c, fix = row
        _, _, field, final, _ = customer_info
        # 每个用户的抽签使用同一序号。强制补齐或零额度后，余下选择已确定。
        if method in ("fixed", "adaptive", "quiet"):
            left = n - j
            priority = method == "adaptive" and first and j < first + 32
            rate = quota / left if method == "fixed" else (1. if priority else .32)
            take = quota > 0 and (quota == left or uniforms[j] < rate)
            quota -= int(take)
        else:
            take = method in ("always", "bound")
        paid.append(int(take and code >= 0))
        if paid[-1] and not first and not table[code] and min(y, c) >= 0 and y != c:
            if y:
                neg += 1
                threshold = gap_limit(neg)
                streak = 0
            else:
                streak += 1
                if streak >= threshold:
                    first = j + 1
        # 每位用户均撤销第一版。仅修订后重新获准的完整动作方可提交。
        choice = fix if take else code
        if method == "bound" and code >= 0:
            values = [code % 2, code // 2]
            values[field] = final[field]
            choice = values[0] + 2 * values[1]
        if method == "expired" or (method == "veto" and y != 0):
            choice = -1
        selected.append(-1 if choice < 0 else table[choice])
    if method in ("fixed", "adaptive", "quiet"):
        assert quota == 0
    return selected, paid, first


def contrast(a, b):
    """配对差为成功指示量之差，未写与误写均不计成功。"""
    diffs = [int(x == 1) - int(y == 1) for x, y in zip(a, b, strict=True)]
    win, loss = diffs.count(1), diffs.count(-1)
    n = win + loss
    # 递推二项系数，从零项开始。
    term = mass = 1
    for step in range(1, min(win, loss) + 1):
        term = term * (n + 1 - step) // step
        mass += term
    prob = min(1., 2 * mass / 2**n)
    rng = Random(115370)
    size = len(diffs)
    stats = sorted(sum(diffs[int(rng.random() * size)] for _ in range(size))
                   for _ in range(10000))
    return [win, loss, prob] + [round(100 * x / size, 4) for x in
                                (win - loss, stats[250], stats[9750])]


def phase(records):
    """同一批实际错误上配对核对，不拿不同分母上的比例作单元差分。"""
    n = bad = seen = easy = invalid = both = plus = minus = 0
    signed = other = repaired = damaged = 0
    for row, customer_info, table in records:
        _, _, _, code, y, c, changed = row
        if min(code, y, c) < 0:
            invalid += 1
            continue
        n += 1
        easy += c
        if table[code]:
            damaged += int(changed >= 0 and not table[changed])
            continue
        bad += 1
        seen += y
        both += int(y and c)
        plus += int(c > y)
        minus += int(y > c)
        _, _, k, final, _ = customer_info
        submitted = (code % 2, code // 2)
        signed += int(submitted[k] != final[k])
        other += int(submitted[1 - k] != final[1 - k])
        repaired += int(changed >= 0 and table[changed])
    return [n, bad, seen, easy, invalid], [both, plus, minus, signed, other, repaired, damaged]


def draws(seed, n):
    r = Random(seed)
    return [r.random() for _ in range(n)]


def randomize(records, reps=REPS):
    methods = ("adaptive", "fixed", "quiet")
    n = len(records)
    logs = {a: [0] * 7 for a in methods}
    d = {a: [] for a in methods[1:]}
    for seed in range(SEED, SEED + reps):
        u = draws(seed, n)
        for name in methods:
            results, paid, t = replay(records, name, u)
            ok = results.count(1)
            stats = [ok, results.count(0), results.count(-1), int(t > 0)]
            stats += [sum(paid[k*n//3:(k+1)*n//3]) for k in range(3)]
            logs[name] = [x + y for x, y in zip(logs[name], stats)]
            if name == "adaptive":
                reference = ok
            else:
                d[name].append(reference - ok)
    result = {a: [round(x / reps, 5) for x in row] for a, row in logs.items()}
    # 固定方案为均匀无放回，条件期望由各用户两条已观察分支直接计算。
    result["uniform_mean"] = sum((n - n//2) * int(row[3] >= 0 and table[row[3]])
                                  + (n//2) * int(row[6] >= 0 and table[row[6]])
                                  for row, _, table in records) / n
    result["mcse"] = {}
    for a, diffs in d.items():
        diffs.sort()
        result["adaptive/" + a] = [sum(x > 0 for x in diffs), diffs.count(0),
            sum(x < 0 for x in diffs), round(sum(diffs) / reps, 5),
            diffs[reps // 40], diffs[reps // 2], diffs[reps * 39 // 40]]
        mean = sum(diffs) / reps
        result["mcse"][a] = round((sum((x - mean)**2 for x in diffs)
                                   / (reps * (reps - 1)))**.5, 5)
    return result


def check(data, part, targets):
    ids = list(range(10)) if part == "dev" else list(range(10, 178))
    n = len(ids)
    assert data["part"] == part and set(data["results"]) == MODELS
    report = {}
    for model, log in data["results"].items():
        rows = log["rows"]
        assert [row[0] for row in rows] == ids
        assert sum(check_row(row) for row in rows) == log["calls"]
        records = [(r, *targets[r[0]]) for r in rows]
        q = sum(r[1] == f[1] for r, f, _ in records)
        draft = sum(r[2] == f[0] for r, f, _ in records)
        scores, paid, out = {}, {}, {}
        for name in METHODS:
            x, paid[name], first = replay(records, name, draws(824900, n))
            scores[name] = x
            out[name] = [x.count(1), x.count(0), x.count(-1), sum(paid[name]), q, draft, first]
        assert out == log["out"], (part, model, out, log["out"])
        if part == "dev":
            report[model] = {"calls": log["calls"], "out": out}
            continue
        windows = [slice(0, 56), slice(56, 112), slice(112, 168)]
        phases, extra = zip(*(phase(records[t]) for t in windows))
        ok = {name: [s[t].count(1) for t in windows] for name, s in scores.items()}
        spend = {name: [sum(s[t]) for t in windows] for name, s in paid.items()}
        pairs = {ab: contrast(*(scores[a] for a in ab.split("/"))) for ab in TESTS}
        assert data["score"][model] == dict(phases=list(phases), phase_ok=ok, pairs=pairs)
        def ratio(x, n):
            return round(100 * x / n, 4) if n else None
        rates = [[ratio(bad, valid), ratio(hits, bad),
                  ratio(both + plus, bad), ratio(plus - minus, bad)]
                 for (valid, bad, hits, _, _), (both, plus, minus, *_) in zip(phases, extra)]
        report[model] = dict(calls=log["calls"], out=out, phases=phases, extra=extra,
            rates=rates, ok=ok, spend=spend, pairs=pairs, random=randomize(records))
    return report


def run():
    if not __debug__:
        raise RuntimeError("assertions required")
    box, db = read()
    users = build(db)
    assert len(users) == 178
    keys = [db["orders"][u[0][0]]["user_id"] for u in users]
    assert len(set(keys)) == 178
    targets = []
    for i, orders in enumerate(users):
        info = customer(i, i if i < 10 else i - 10, 10 if i < 10 else 168)
        targets.append((info, database(box, db, orders[0], info[3])))
    summary = dict(users=178, executions=5 * len(users), seed_start=SEED, reps=REPS)
    for part, name in (("dev", "dev113.json"), ("test", "test114.json")):
        summary[part] = check(json.loads((ROOT / name).read_text(encoding="utf8")), part, targets)
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, separators=(",", ":")))
