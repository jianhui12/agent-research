"""只读封存交互。首次披露前打分，后续批准、执行、重签与终态仅作标签。"""
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from .link_events import _issued
from .suffix_audit import observations, require


PANELS = {"lattice47": ("v47",), "field48": ("v47",), "closure49": ("v47", "v49")}
SHRINK = 8
LOSS = 4


def features(prefix, action):
    """只传入已公开的前缀与即将签发的载荷。三个二值量，顺序见文档。"""
    turns = [s.casefold() for role, s in prefix if role == "customer"]
    scope = any(re.search(r"\b(?:both|two|all|only|nothing else|no other)\b", s)
                for s in turns)
    update = any(re.search(r"\b(?:actually|instead|rather|correction|switch|also|another)\b", s)
                 for s in turns)
    single = len(action["kwargs"].get("item_ids", [])) == 1
    return "".join(str(int(b)) for b in (single, scope, update))


@dataclass(frozen=True)
class Case:
    cell: str  # 空串表示未正式披露
    immediate: bool
    strict: int
    wrong: int
    events: frozenset = frozenset()

    @property
    def harm(self):
        return int(self.immediate and self.wrong)


def describe(h, issued, attempts, trace, score):
    """限定已核对 score 与 strict 相等、至多一次写入的历史臂。"""
    first = min(issued, default=None)
    cell = "" if first is None else features(h[:first], issued[first]["t"]["action"])
    accepted = [(j, k) for j, k, s in attempts if s == "accepted"]
    require(score in (0, 1) and score <= len(accepted) <= 1)
    expired = {x["index"] for x in trace if x["kind"] == "invalidated"}
    paid = None
    if accepted:
        j, token = accepted[0]
        require([x["issued"] for x in trace if x["kind"] == "dispatch"
                 and x["index"] == j] == [j - 2])
        paid = j - 2
        require(paid in issued and issued[paid]["approved"] and
                issued[paid]["token"] == token and j not in expired)

    events = set()
    if first is not None and issued[first]["approved"]:
        events.add("first_approved")
    old = None
    for i, offer in sorted(issued.items()):
        if (old is not None and offer["renewed"] and old + 2 in expired
                and not issued[old]["approved"]):
            tag = "renew" if offer["token"] != issued[old]["token"] else "retry"
            events.add(tag)
            if offer["approved"]:
                events.add(tag + "_approved")
                if paid == i:
                    events.add(tag + "_accepted")
                    if score:
                        events.add(tag + "_strict")
        old = i
    return Case(cell, paid is not None and paid == first, int(score),
                len(accepted) - int(score), frozenset(events))


def counts(rows):
    c = Counter(n=len(rows), disclosed=sum(bool(r.cell) for r in rows),
                accepted=sum(r.strict + r.wrong for r in rows),
                strict=sum(r.strict for r in rows), wrong=sum(r.wrong for r in rows),
                immediate=sum(r.immediate for r in rows), harm=sum(r.harm for r in rows))
    c["later_accepted"] = c["accepted"] - c["immediate"]
    c["later_wrong"] = c["wrong"] - c["harm"]
    c["first_approved"] = 0
    for tag in ("renew", "retry"):
        for suffix in ("", "_approved", "_accepted", "_strict"):
            c[tag + suffix] = 0
    c.update(k for r in rows for k in r.events)
    return c


def check_arm(source, arm, rows):
    audit = source["arms"][arm]
    labels = source["lattice"]["arms"][arm]
    c = counts(rows)
    require(c["n"] == audit["n"] == 192 and c["disclosed"] == audit["disclosed_users"])
    require(audit["ticket_fail"] == audit["after_stop"] == 0)
    require(c["strict"] == audit["score"] == audit["strict"] == labels["strict"])
    require(c["accepted"] == audit["accepted"] == audit["accepted_users"])
    require(c["wrong"] == audit["extra_effects"] == audit["extra_effects_users"]
            == labels["wrong_write"])
    for name in ("renew", "retry"):
        for suffix in ("", "_approved", "_accepted", "_strict"):
            require(c[name + suffix] == labels.get(name + suffix, 0))


def read_panel(name, seen):
    stem = "dav_live_" + name
    require((Path("results") / (stem + "_pool") / "closed.json").is_file())
    source = json.loads((Path("docs/lattice") / (name + ".json")).read_text(encoding="utf8"))
    ledger = source["ledger"]
    require(ledger["study"] == name)
    digest = sha256()
    data = {arm: [] for arm in PANELS[name]}
    with (Path("results") / stem / "panel.jsonl").open("rb") as stream:
        for i, line in enumerate(stream):
            digest.update(line)
            row = json.loads(line)
            require(row["index"] == i and row["group"] and row["group"] not in seen)
            seen.add(row["group"])
            for arm, rows in data.items():
                e = row["arms"][arm]
                h, cand, _, attempts = observations(e)
                rows.append(describe(h, _issued(e, h, cand), attempts, e["trace"], e["y"]))
    require(digest.hexdigest() == ledger["sha256"])
    for arm, rows in data.items():
        check_arm(source, arm, rows)
    return data, ledger["sha256"]


def fit(rows):
    """三类结果共用一张频数表。桶内向全局分布收缩，保留整数比例以处理并列。"""
    exposed = [r for r in rows if r.cell]
    require(bool(exposed))
    by_cell = defaultdict(list)
    for r in exposed:
        by_cell[r.cell].append(r)

    def tally(batch):
        return (sum(r.harm for r in batch), sum(r.immediate and r.strict for r in batch),
                sum(not r.immediate for r in batch))

    prior = tuple(n + 1 for n in tally(exposed))
    model = {"global": prior}
    for cell, batch in sorted(by_cell.items()):
        model[cell] = tuple(n * sum(prior) + SHRINK * g
                            for n, g in zip(tally(batch), prior))
    return model


def predict(model, cell):
    bad, good, rest = model.get(cell, model["global"])
    total = bad + good + rest
    return {"harm": bad / total, "immediate": (bad + good) / total,
            "conditional": bad / (bad + good), "flag": LOSS * bad >= good}


def metrics(pairs):
    n = len(pairs)
    plus = [p for p, y in pairs if y]
    minus = [p for p, y in pairs if not y]
    auc = (sum((a > b) + .5 * (a == b) for a in plus for b in minus)
           / (len(plus) * len(minus))) if plus and minus else None
    return dict(n=n, positives=len(plus), observed=len(plus) / n if n else None,
                predicted=sum(p for p, _ in pairs) / n if n else None,
                brier=sum((p-y)**2 for p, y in pairs) / n if n else None, auc=auc)


def assess(model, rows):
    c = counts(rows)
    forecast = [(r, predict(model, r.cell)) for r in rows if r.cell]
    flagged = [r for r, p in forecast if p["flag"]]
    blocked = counts([r for r in flagged if r.immediate])
    gate = dict(flagged=len(flagged), blocked=blocked["n"], blocked_wrong=blocked["wrong"],
                blocked_strict=blocked["strict"], retained_strict=c["strict"]-blocked["strict"],
                retained_wrong=c["wrong"]-blocked["wrong"],
                utility_delta=LOSS * blocked["wrong"] - blocked["strict"])
    out = dict(counts=c, gate=gate, cells=dict(sorted(Counter(r.cell for r, _ in forecast).items())),
               unseen=sum(r.cell not in model for r, _ in forecast))
    base = predict(model, "global")
    for name, field in (("harm", "harm"), ("immediate", "immediate"), ("conditional", "wrong")):
        pairs = [(p[name], getattr(r, field)) for r, p in forecast
                 if name != "conditional" or r.immediate]
        out[name] = dict(stratified=metrics(pairs), constant=metrics([(base[name], y) for _, y in pairs]))
    return out


def compute():
    seen, panels, digests = set(), {}, {}
    for name in PANELS:
        panels[name], digests[name] = read_panel(name, seen)
    a, b = panels["lattice47"]["v47"], panels["field48"]["v47"]
    model = fit(a + b)
    left, right = panels["closure49"]["v47"], panels["closure49"]["v49"]
    paired = Counter()
    for x, y in zip(left, right):
        for tag, u, v in (("disclosed", bool(x.cell), bool(y.cell)),
                          ("immediate", x.immediate, y.immediate), ("harm", x.harm, y.harm)):
            paired[f"{tag}_{int(u)}{int(v)}"] += 1
        if x.cell and y.cell and x.cell == y.cell:
            paired["same_cell"] += 1
    return dict(panel_sha256=digests, customers=len(seen), shrink=SHRINK, loss=LOSS,
                threshold=1 / (1 + LOSS), dev_counts=counts(a + b),
                dev_model={k: predict(model, k) for k in model},
                cross_panel={"train47_test48": assess(fit(a), b), "train48_test47": assess(fit(b), a)},
                closure49={"v47": assess(model, left), "v49": assess(model, right), "paired": paired})


if __name__ == "__main__":
    print(json.dumps(compute(), sort_keys=True, allow_nan=False))
