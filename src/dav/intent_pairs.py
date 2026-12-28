"""只读比较 v33 与 long33 第一次正式披露，分离话术和交易方案变化。"""
from collections import Counter
import json
from pathlib import Path

from .intent_scope import ticket, valid
from .intent_single import study
from .live_env import load
from .op_policy import WRITES
from .suffix_audit import observations, require
from .tx_audit import replay
from .tx_policy import key


def initial(e):
    h, cand, _, attempts = observations(e)
    for x in e["trace"]:
        if x["kind"] not in ("disclose", "redisclose"):
            continue
        i = x["index"]
        if i >= len(h):
            return
        a, = (a for j,s,a in cand if j == i and s == "plan")
        t = ticket(h[:i], a, x.get("form", "full"))
        require(t and t["scope"] == x["version"] and t["ask"] == h[i][1])
        reply = h[i+1][1] if i+1 < len(h) and h[i+1][0] == "customer" else ""
        return dict(prefix=h[:i], a=a, fields=t["scope"], source=t["source"],
                    text=t["ask"]["kwargs"]["content"], stop=int("###STOP###" in reply),
                    agreed=int(bool(reply) and valid(h[:i+2], t)), ok=e["y"],
                    accepted=int((i+2, key(a), "accepted") in attempts))


def compare(e, other, refs):
    x, y = initial(e), initial(other)
    c = Counter(n=1, both=int(bool(x and y)))
    if not x or not y or x["text"] == y["text"] or any(
            x[k] != y[k] for k in ("prefix","a","fields","source")):
        return c
    c["paired"] += 1
    c["exact"] += int(key(x["a"]) in refs)
    for k in ("stop","agreed","accepted","ok"):
        c["brief_"+k] += x[k]
        c["long_"+k] += y[k]
        c["brief_only_"+k] += int(x[k] > y[k])
        c["long_only_"+k] += int(y[k] > x[k])
    c["brief_chars"] += len(x["text"])
    c["long_chars"] += len(y["text"])
    return c


def stage(e, ref):
    """每题仅一次。若同一正确草案曾多次出现，以最后一次正式披露为准。"""
    h, cand, _, attempts = observations(e)
    if e["y"]:
        return "success"
    if any(k == ref and outcome == "accepted" for i,k,outcome in attempts):
        return "correct_write_no_reward"
    matches = {i for i,s,a in cand if key(a) == ref}
    if not matches:
        return "no_exact_candidate"
    plans = {i for i,s,a in cand if s == "plan" and key(a) == ref}
    used = [x["index"] for x in e["trace"] if x["kind"] in ("disclose","redisclose")
            and x["index"] in plans and x["index"] < len(h)]
    if not used:
        return "no_exact_disclosure"
    i = max(used)
    if i+1 < len(h) and h[i+1][0] == "customer" and "###STOP###" in h[i+1][1]:
        return "stop_at_exact"
    return "other_after_exact"


def main():
    root = Path("results/external_tau_59a200c")
    rows, arms, info = replay(Path("results/dav_live_ic33"), "dev", study(root,"ic33"))
    require(arms[-1] == "v33" and "long33" in arms and len(rows) == 12)
    cat = load(root)["retail/train"]
    results, by, loss, plain = Counter(), {}, Counter(), Counter()
    for r in rows:
        refs = [dict(name=a.name, kwargs=a.kwargs) for a in cat[r["index"]].actions if a.name in WRITES]
        require(len(refs) == 1)
        results.update(compare(r["arms"]["v33"], r["arms"]["long33"], set(map(key,refs))))
        cause = stage(r["arms"]["v33"], key(refs[0]))
        loss[cause] += 1
        if r["arms"]["plain"]["y"]:
            plain[cause] += 1
        kind = refs[0]["name"].split("_")[0]
        b = by.setdefault(kind, Counter())
        b["n"] += 1
        for a in arms:
            if "_" not in a:
                b[a] += r["arms"][a]["y"]
    require(set(by) == {"modify","exchange","return","cancel"} and all(x["n"] == 3 for x in by.values()))
    print(json.dumps(dict(ledger=info, first=results, strata=by, stages=loss,
                          among_plain_successes=plain), sort_keys=True))


if __name__ == "__main__":
    main()
