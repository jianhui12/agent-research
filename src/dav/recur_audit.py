"""按 v124 用户与 v125 的原始模型行复核两条主策略。不调用模型。"""
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from random import Random

from .recur_cases import cases
from . import recur_live as live


FROZEN = {
    "dev": [8, "ba314d7268e00d5059fc34553e594f79b49c43dcbe5fabc5b2104c6c01c0b00e"],
    "test": [384, "d301db52a0b028b733fd257275a57e43d103c2a9d9f2d7fbd14ff53f0a85c04a"],
}
MODELS = {
    "gemma2:9b": "ff02c3702f322b9e075e9568332d96c0a7028002f1a5a056e0a6784320a4db0b",
    "qwen3:8b": "500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41",
}
PIN = "59a200c6d575d595120f1cb70fea53cef0632f6b"
IMAGE = "sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd"


def require(ok, why):
    if not ok:
        raise ValueError(why)


def raw_cases(part):
    batch = list(cases(part))
    raw = json.dumps([asdict(x) for x in batch], separators=(",", ":"), sort_keys=True)
    require([len(batch), sha256(raw.encode()).hexdigest()] == FROZEN[part], "case drift")
    return batch


def prompts(c, row):
    """逆菜单得到返回序号，独立核对实际调用次数与模型可见信息。"""
    require(len(row) == 7, "row width")
    for value, n in zip(row, (2, 4, 4, 4, 4, 2, 2)):
        require(type(value) is int and -1 <= value < n, "response range")
    count = row[:3].index(-1)+1 if -1 in row[:3] else 6+int(row[3] >= 0)
    def trace(customer):
        actions = list(row)
        for i in (1, 2, 3, 4):
            if row[i] >= 0:
                actions[i] = (c.edits if i == 4 else c.order).index(row[i])
        if row[3] < 0:
            del actions[5]
        records = []
        def answer(question, choices):
            require(c.uid not in question, "customer index visible")
            records.append((question, choices))
            return actions[len(records)-1]
        require(live.interact(customer, answer) == row and len(records) == count, "trace")
        return records
    public = trace(c)
    twin = replace(c, final=c.final ^ (1 << c.field), bad=1-c.bad)
    require(public == trace(twin), "unpaid truth visible")
    # 改变末次公开话语，前三次推理的输入不应改变。
    require(public[:3] == trace(replace(c, bad=1-c.bad))[:3], "future edit visible")
    # 猜测第一次未披露值时，能否看到它只取决于最初问了哪件。
    other = trace(replace(c, first=c.first ^ (1 << c.miss)))
    prefix = 1 if row[0] == c.miss else 2
    require(public[:prefix] == other[:prefix], "initial hidden value visible")
    return count


def selections(n, read):
    """直接跳到下一次取证位置。read 仅在已决定付费时调用。"""
    require(0 <= n <= 48, "window")
    paid = []
    i = 2
    clean = 0
    while i < n and len(paid) < 24:
        paid.append(i)
        if read(i):
            i += 1
        else:
            clean += 1
            i += 1 + int(clean < 5) + int(clean < 19)
    return frozenset(paid), frozenset(range(1, n, 2))


def bits(code):
    return [code % 2, code // 2]


def rebuild(row, attested=None):
    """未购买时仅见模型回答。购买后额外接收一项 (商品序号,值)。"""
    if min(row[:3]) < 0 or (attested is None and row[4] < 0):
        return -1
    values = bits(row[2])
    slot, choice = attested if attested is not None else divmod(row[4], 2)
    values[slot] = choice
    return values[0] + 2*values[1]


def database(c, code=None):
    """直接按价目、款式和账务约定生成完整的初态或终态。"""
    order = "#" + c.uid
    ids = ["0x", "1x"] if code is None else ["0%d" % (code % 2), "1%d" % (code // 2)]
    product = {}
    lines = []
    for i, (name, low, high) in enumerate(c.items):
        style = {"x": "标准", "0": low, "1": high}
        price = ({"x": 100, "0": 90, "1": 115}, {"x": 130, "0": 120, "1": 145})[i]
        product[str(i)] = dict(name=name, variants={
            str(i)+j: dict(available=True, options={"款式": value}, price=price[j])
            for j, value in style.items()})
        j = ids[i][1]
        lines.append(dict(item_id=ids[i], product_id=str(i), name=name,
                          options={"款式": style[j]}, price=price[j]))
    ledger = []
    if code is not None:
        delta = (-20, 5, 5, 30)[code]
        ledger.append(dict(transaction_type="refund" if delta < 0 else "payment",
                           amount=abs(delta), payment_method_id="card"))
    invoice = dict(order_id=order, user_id=c.uid, items=lines, payment_history=ledger,
                   status="pending" if code is None else "pending (item modified)")
    account = dict(payment_methods={"card": {"source": "credit_card"}}, orders=[order])
    return dict(users={c.uid: account}, products=product, orders={order: invoice})


def expired(c, row):
    def forbidden(**kw):
        raise ValueError("expired write")
    require(live.transact(forbidden, c, row, row[2], expired=True) == -1, "expired spend")
    return int(min(row[:3]) >= 0)


def replay(fn, c, row, take, proposal):
    """在模型执行路径外构造预期终态，逐次拦截实际交易与评分参照调用。"""
    expected = -1 if proposal < 0 else int(proposal == c.final)
    calls = [] if proposal < 0 else [proposal, c.final]
    def watch(data, order_id, item_ids, new_item_ids, payment_method_id):
        require(calls and data == database(c), "initial database")
        target = database(c, calls.pop(0))
        bill = target["orders"]["#"+c.uid]
        require(order_id == "#"+c.uid and item_ids == ["0x", "1x"] and
                payment_method_id == "card" and
                new_item_ids == [item["item_id"] for item in bill["items"]], "arguments")
        receipt = fn(data=data, order_id=order_id, item_ids=item_ids, new_item_ids=new_item_ids,
                     payment_method_id=payment_method_id)
        require(data == target and json.loads(receipt) == bill, "database or receipt")
        return receipt
    require(live.result(watch, c, row, take) == [int(take), expected] and not calls, "write")
    return expected


def contrast(d):
    # 逐流卷积对称符号分布，独立核对正式统计的双侧检验与预定重抽序列。
    pmf = Counter({0: 1})
    for x in d:
        next_pmf = Counter()
        for v, num in pmf.items():
            next_pmf[v+x] += num
            next_pmf[v-x] += num
        pmf = next_pmf
    total = sum(d)
    p = sum(cnt for v, cnt in pmf.items() if abs(v) >= abs(total))/sum(pmf.values())
    r, n = Random(59631), len(d)
    draws = sorted(sum(d[int(r.random()*n)] for _ in d) for _ in range(10000))
    def points(s):
        return round(100*s/(48*n), 5)
    return dict(d=d, net=total, interval=[points(draws[249]), points(draws[9749])],
                pp=points(total), p=p)


def ceilings(gains, base, k):
    """同一窗口恰好 k 次时，按逐客可见结局差排序求事后极值。"""
    gains = sorted(gains)
    n = len(gains)
    require(n and 0 <= k <= n, "oracle window")
    return [base+sum(gains[:k]), base+sum(gains[n-k:]), base+k*sum(gains)/n]


def classify(summary, c, row, take, code, outcome):
    summary["paid"] += int(take)
    summary["missed"] += int(not take and c.bad)
    if outcome < 0:
        fail = row[:3].index(-1) if -1 in row[:3] else 3
        summary["stops"][fail] += 1
    elif outcome == 0:
        edit = divmod(row[4], 2)
        attested = c.field, bits(c.final)[c.field]
        if take:
            cause = 0
        elif edit == attested:
            cause = 1
        elif edit[0] != c.field:
            cause = 2
        else:
            cause = 3 if c.bad else 4
        mask = bits(code ^ c.final)
        kind = mask[c.field] + 2*mask[1-c.field] - 1
        summary["errors"][cause][kind] += 1
        require(not take or kind == 1, "paid field failed")


def arm():
    return dict(paid=0, missed=0, errors=[[0, 0, 0] for _ in range(5)],
                stops=[0]*4, out=[0]*3, bounds=[0]*3)


def inspect(fn, batch, logs):
    require(len(batch) == len(logs["rows"]), "length")
    stage = Counter(carry_mid_edit=0, carry_draft=0, carry_mid_spoil=0)
    arms = [arm(), arm()]
    streams = [[[], [], []], [[], [], []]]
    for pos in range(0, len(batch), 48):
        block = batch[pos:pos+48]
        n = len(block)
        allocation = selections(n, lambda i: block[i].bad)
        require(n < 48 or all(len(x) == 24 for x in allocation), "quota")
        gains, base = [], 0
        for outcomes in streams:
            for outcome in outcomes:
                outcome.append(0)
        for i, c in enumerate(block):
            record = logs["rows"][pos+i]
            require(len(record) == 3, "record width")
            row = record[0]
            stage["calls"] += prompts(c, row)
            stage["expired_blocked"] += expired(c, row)
            q, a, mid, whole, patch, _, _ = row
            stage["asked_missing"] += q == c.miss
            stage["first_ok"] += a == c.first
            stage["mid_ok"] += mid == c.mid
            stage["mid_fixed"] += 0 <= a != c.first and mid == c.mid
            stage["mid_broke"] += a == c.first and 0 <= mid != c.mid
            stage["whole_ok"] += whole == c.final
            attested = c.field, bits(c.final)[c.field]
            stage["edit_visible_ok"] += divmod(patch, 2) == (c.field, attested[1] ^ c.bad)
            stage["edit_true_ok"] += divmod(patch, 2) == attested
            options = [rebuild(row), rebuild(row, attested)]
            no, yes = [int(x == c.final) for x in options]
            stage["no_ok"] += no
            stage["full_ok"] += yes
            stage["saved"] += yes > no
            stage["hurt"] += yes < no
            stage["carry"] += mid >= 0 and not yes
            if mid >= 0 and not yes:
                other = 1-c.field
                if other == c.mid_f:
                    stage["carry_mid_edit"] += 1
                elif bits(a)[other] != bits(c.first)[other]:
                    stage["carry_draft"] += 1
                else:
                    stage["carry_mid_spoil"] += 1
            base += no
            gains.append(yes - no)
            for j, selected in enumerate(allocation):
                take = i in selected
                code = options[int(take)]
                outcome = replay(fn, c, row, take, code)
                stage["tool_calls"] += 2*int(outcome != -1)
                logged = record[j+1]
                require(logged == [int(take), outcome] and all(type(v) is int for v in logged),
                        "schedule or score at " + str(pos+i))
                streams[j][1-outcome][-1] += 1
                classify(arms[j], c, row, take, code, outcome)
        for j, selected in enumerate(allocation):
            bound = ceilings(gains, base, len(selected))
            arms[j]["bounds"] = [a+b for a,b in zip(arms[j]["bounds"], bound)]
    require(stage["calls"] == logs["calls"], "inference count")
    for a, by_stream in zip(arms, streams):
        a["out"] = [sum(x) for x in by_stream]
        ok, fail, stop = a["out"]
        require(sum(a["stops"]) == stop and sum(map(sum, a["errors"])) == fail
                and a["bounds"][0] <= ok <= a["bounds"][1], "partition")
    require(stage["carry"] == sum(stage[k] for k in
            ("carry_draft", "carry_mid_edit", "carry_mid_spoil")), "carry attribution")
    report = dict(stage=dict(stage), adaptive=arms[0], alternate=arms[1])
    if len(batch) == 384:
        report["stats"] = dict(arms=streams)
        for i, key in enumerate(["correct", "wrong"]):
            d = [a-b for a, b in zip(streams[0][i], streams[1][i])]
            report["stats"][key] = contrast(d)
    return report


def verify(raw, fn):
    require(__debug__, "permission assertions disabled")
    part = raw["split"]
    require(raw["manifest"] == FROZEN[part] and raw["models"] == MODELS and
            raw["pin"] == PIN == live.PIN and raw["image"] == IMAGE and
            set(raw["results"]) == set(MODELS), "metadata")
    dev, test = raw_cases("dev"), raw_cases("test")
    require(len({c.uid for c in dev+test}) == 392, "duplicate customer")
    require(not ({i[0] for c in dev for i in c.items} & {i[0] for c in test for i in c.items}),
            "shared catalog")
    batch = dev if part == "dev" else test
    reports = {}
    for model, log in raw["results"].items():
        require(raw["vram"][model] > 0, "GPU metadata")
        reports[model] = inspect(fn, batch, log)
    if part == "test":
        stats = {k: v["stats"] for k,v in reports.items()}
        p = {k: v["correct"]["p"] for k,v in stats.items()}
        for k,v in stats.items():
            v["holm"] = min(1., max(2*min(p.values()), p[k]))
        require(stats == raw["stats"], "published statistics")
    return dict(split=part, users=len(batch), results=reports)


if __name__ == "__main__":
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    tool = live.Sandbox(live.ROOT).tools["retail", "modify_pending_order_items"]
    print(json.dumps(verify(data, tool), sort_keys=True, separators=(",", ":")))
