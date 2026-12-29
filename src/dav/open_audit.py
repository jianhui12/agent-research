"""只读复核开放式意图获取开发面板。参考操作限评分端使用，输出仅含分组汇总。"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from .open_sample import study
from .intent_audit import counts
from .intent_chain import empty_reward, trajectory
from .intent_pairs import stage
from .intent_replay import score_replay
from .intent_scope import ticket, valid
from .live_env import load
from .op_policy import WRITES
from .suffix_audit import observations, require
from .suffix_report import report
from .tx_audit import replay
from .tx_policy import key


FIELDS = {"order", "item", "operation", "variant", "payment", "reason", "other"}


def _indexed(events, kind):
    xs = [x for x in events if x["kind"] == kind]
    by = {x["index"]: x for x in xs}
    require(len(by) == len(xs))
    return by


def open_stats(e, ref, strict):
    """逐次对比提问前与首个非补读决策点，保留从未入池和未派发的记录。"""
    h, cand, _, attempts = observations(e)
    events = e.get("trace", [])
    spaces = _indexed(events, "space")
    asks = _indexed(events, "open_ask")
    rebuilt = _indexed(events, "rebuild")
    pools, answers = {}, set()
    c = Counter(spaces=len(spaces), decided=len(asks), rebuild=len(rebuilt))
    for i, x in spaces.items():
        require(0 < i <= len(h))
        pool = pools[i] = set(map(key, x["choices"]))
        require(len(pool) == len(x["choices"]) and all(ticket(h[:i], a) for a in x["choices"]))
        c.update(empty=int(not pool), multiple=int(len(pool) > 1),
                 prior=int(bool(x.get("prior"))), exact_pool=int(ref in pool))

    # 只认实际发出的正式披露。提问与普通回复均不能代替授权。
    disclosed = {x["index"]: x for x in events if x["kind"] in ("disclose", "redisclose")
                 and x["index"] < len(h)}
    redeemed = {x["index"] for x in events if x["kind"] == "redeem"}
    exact = {i: a for i, src, a in cand if src == "plan" and key(a) == ref and i in disclosed}
    approved, accepted = set(), set()
    for i, a in exact.items():
        t = ticket(h[:i], a, disclosed[i].get("form", "full"))
        require(t and h[i] == ("agent", t["ask"]) and t["scope"] == disclosed[i]["version"])
        if valid(h[:i+2], t):
            approved.add(i)
            if i+2 in redeemed and (i+2, ref, "accepted") in attempts:
                accepted.add(i)

    for i, x in asks.items():
        require(i in pools and i not in disclosed and x["field"] in FIELDS)
        if i == len(h):
            require(e["reason"] == "timeout")
            c["undispatched"] += 1
            continue
        require(h[i][0] == "agent" and h[i][1]["name"] == "respond")
        reply = h[i+1][1] if i+1 < len(h) and h[i+1][0] == "customer" else ""
        stop = "###STOP###" in reply
        if reply and not stop:
            answers.add(i)
        c["field_" + x["field"]] += 1
        c.update(sent=1, answered=int(bool(reply)), stop=int(stop), usable=int(i in answers),
                 before_empty=int(not pools[i]), before_exact=int(ref in pools[i]),
                 immediate_write=int(any(j == i+2 for j, _, _ in attempts)),
                 later_exact_disclosure=int(any(j > i for j in exact)),
                 later_exact_accept=int(any(j > i for j in accepted)), later_strict=strict)

    seen = set()
    for j, x in rebuilt.items():
        i = x["asked"]
        require(i in answers and i not in seen and j in pools and j >= i+2 and (j-i)%2 == 0)
        seen.add(i)
        for k in range(i+2, j, 2):
            require(h[k][0] == "agent" and h[k][1]["name"].startswith(("get_", "find_user_id_"))
                    and h[k+1][0] == "tool")
        before, after = pools[i], pools[j]
        added = ref in after and ref not in before
        sent = ref in after and j in exact
        ok = sent and j in accepted
        c.update(via_read=int(j > i+2), empty_to_nonempty=int(not before and bool(after)),
                 changed=int(before != after), removed_wrong=int(bool((before-after)-{ref})),
                 added_exact=int(added), lost_exact=int(ref in before and ref not in after),
                 after_exact=int(ref in after), exact_disclosed=int(sent),
                 exact_approved=int(sent and j in approved), exact_accepted=int(ok),
                 exact_strict=int(ok and strict), added_disclosed=int(added and sent),
                 added_approved=int(added and j in approved), added_accepted=int(added and ok),
                 added_strict=int(added and ok and strict))
    c["no_rebuild"] = len(answers - seen)
    c.update({k + "_tasks": int(v > 0) for k, v in c.items()})
    return c


def compare(e, other, a, b):
    """每用户仅计一次。在首次动作分歧时另查主臂是否发起开放提问。"""
    c = Counter(n=1, strict_win=int(a["chain"]["strict"] > b["chain"]["strict"]),
                strict_loss=int(a["chain"]["strict"] < b["chain"]["strict"]),
                cover_win=int(a["all"]["covered"] > b["all"]["covered"]),
                cover_loss=int(a["all"]["covered"] < b["all"]["covered"]))
    hist, d = e["hist"], other["hist"]
    i = next((j for j, (x, y) in enumerate(zip(hist, d)) if x != y), None)
    if i not in _indexed(e.get("trace", []), "open_ask") or d[i][0] != "agent":
        return c
    c["same_history"] = 1
    s = _indexed(e["trace"], "space")[i]
    t = _indexed(other.get("trace", []), "space").get(i)
    if t and set(map(key, s["choices"])) == set(map(key, t["choices"])):
        c.update(same_pool=1, ask_win=int(e["y"] > other["y"]), ask_loss=int(e["y"] < other["y"]),
                 ask_strict_win=c["strict_win"], ask_strict_loss=c["strict_loss"])
    return c


def detail(e, refs, guarded):
    ref = key(refs[0])
    chain = trajectory(e, refs)
    extra = [x for x in e["calls"] if x["role"] in ("propose", "judge")]
    require(len(extra) == e["review"] <= 2)
    cost = Counter(calls=len(e["calls"]), extra=len(extra), extra_s=sum(x["seconds"] for x in extra))
    return dict(all=counts(e, refs, guarded), chain=chain, loss=Counter([stage(e, ref)]),
                cost=cost, opened=open_stats(e, ref, chain["strict"]))


def collect(name, rescore=False):
    root = Path("results/external_tau_59a200c")
    path = Path("results/dav_live_"+name)
    panels = study(root, name)
    s = report(path, panels["dev"])
    rows, arms, ledger = replay(path, "dev", panels)
    main = [a for a in arms if not a.startswith(("clone_", "fresh_"))]
    require(1 <= len(rows) == s["n"] == len(panels["dev"]) <= 12 and
            arms[-1] == s["target"] and ledger["sha256"] == s["sha256"])
    cat = load(root)["retail/train"]
    if rescore:
        scores = score_replay(rows, cat, main)
        empty = Counter()
        for r in rows:
            neutral, unchanged = empty_reward(r)
            empty.update(n=1, reward=neutral, unchanged=unchanged)
            for k in main:
                empty[k+"_ok_empty"] += neutral * r["arms"][k]["y"]
        require(all(scores[k]["score"] == s["arms"][k]["ok"] for k in main))
        return dict(ledger=ledger, scores=scores, empty=empty)
    manifest = json.loads((path/"manifest.json").read_text())
    closed = json.loads(path.with_name(path.name+"_pool").joinpath("closed.json").read_text())
    require(manifest["commit"] == s["commit"] and manifest["pid"] == ledger["pid"])
    s.update(pid=manifest["pid"], study=manifest["study"], models=manifest["models"],
             gpu_seconds=closed["gpu_seconds"])
    by = {k:defaultdict(Counter) for k in main}
    strata, pairs, repeat = defaultdict(Counter), defaultdict(Counter), Counter()
    for r in rows:
        refs = [dict(name=x.name, kwargs=x.kwargs) for x in cat[r["index"]].actions if x.name in WRITES]
        require(len(refs) == 1)
        row = r["arms"]
        kind = refs[0]["name"].split("_")[0]
        strata[kind]["n"] += 1
        d = {}
        for arm, e in row.items():
            if arm not in by:
                a = counts(e,refs,True)
                repeat.update({k:a[k] for k in ("ticket_fail","ticket_ok","writes")})
                continue
            d[arm] = detail(e, refs, arm != "plain")
            for label, v in d[arm].items():
                by[arm][label].update(v)
            strata[kind][arm] += e["y"]
            strata[kind][arm+"_strict"] += d[arm]["chain"]["strict"]
        t = arms[-1]
        for arm in main:
            if arm != t:
                pairs[arm].update(compare(row[t], row[arm], d[t], d[arm]))
    for arm, data in by.items():
        require(sum(data["loss"].values()) == s["n"] and data["cost"]["extra"] == s["arms"][arm]["extra"])
        require(all(data["all"][f] == s["arms"][arm][f] for f in ("ok","writes")))
    s["audit"]["repeated"] = repeat
    s.update(details=by, strata=strata, paired=pairs)
    return s


def main():
    parser = ArgumentParser()
    parser.add_argument("name", choices=("oi37","oi38","oi39"))
    parser.add_argument("--replay", action="store_true")
    opt = parser.parse_args()
    require(__debug__)
    print(json.dumps(collect(opt.name, opt.replay), allow_nan=False))


if __name__ == "__main__":
    main()
