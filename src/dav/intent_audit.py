"""复算开发集、授权依赖、分层以及配对误差。只输出汇总。"""
import json
from collections import Counter
from pathlib import Path
import sys

from .intent_scope import ticket, valid
from .intent_sample import splits
from .live_env import load
from .op_policy import WRITES
from .suffix_report import report
from .suffix_audit import require, observations
from .tx_policy import key


def counts(e, refs, guarded):
    h, cand, _, attempts = observations(e)
    target = Counter(map(key, refs))
    candidates = Counter(k for i, k in {(i, key(a)) for i, _, a in cand})
    accepted = Counter(k for i, k, s in attempts if s == "accepted")
    missing = target - candidates
    c = Counter(n=1, ok=e["y"], writes=len(attempts), no_write=int(not attempts),
                refs=sum(target.values()), hit=sum((target & accepted).values()),
                extra_effects=sum((accepted-target).values()),
                covered=int(target <= candidates), absent=sum(missing.values()),
                partial=int(0 < sum((target & accepted).values()) < len(refs)))
    if not guarded:
        return c
    events = e["trace"]
    for tag in ("bound", "blocked", "field_patch", "invalidated", "pause", "scope_ask",
                "opportunity", "redisclose", "disclose", "rejected", "repaired", "target_ask", "recover_read"):
        c[tag] = sum(x["kind"] == tag for x in events)
        c[tag + "_tasks"] = int(c[tag] > 0)
    tickets = {}
    for x in events:
        kind = x["kind"]
        if kind not in ("scope_ask", "disclose", "redisclose"):
            continue
        i = x["index"]
        if i >= len(h):
            require(e["reason"] == "timeout")
            c["undispatched"] += 1
            continue
        require(h[i][0] == "agent" and h[i][1]["name"] == "respond")
        reply = h[i+1][1] if i+1 < len(h) and h[i+1][0] == "customer" else ""
        if kind == "scope_ask":
            c["ask_sent"] += 1
            c["ask_stop"] += int("###STOP###" in reply)
            c["ask_ok"] += e["y"]
            continue
        plans = [a for j, src, a in cand if j == i and src == "plan"]
        require(len(plans) == 1)
        t = ticket(h[:i], plans[0], x.get("form","full"))
        require(t and t["ask"] == h[i][1] and t["scope"] == x["version"])
        tickets[i] = (t, kind)
        c["sent"] += 1
        c["exact_disclosed"] += int(key(t["action"]) in target)
        if "###STOP###" in reply:
            c["confirm_stop"] += 1
            c["yes_stop"] += int(reply.strip().lower().startswith("yes"))
            c["exact_stop"] += int(key(t["action"]) in target)
        if kind == "redisclose":
            fields = set(x["changed"])
            c["changed_method"] += int(bool(fields & {"payment", "payment_method_id"}))
            c["changed_goods"] += int(bool(fields & {"items", "variants", "item_ids", "new_item_ids"}))
            c["changed_amount"] += int("amount" in fields)
    for i, token, outcome in attempts:
        t, kind = tickets.get(i-2, (None, None))
        verified = bool(t and key(t["action"]) == token and valid(h[:i], t) and any(
            x["kind"] == "redeem" and x["index"] == i for x in events))
        c["ticket_ok"] += int(verified)
        c["ticket_fail"] += int(not verified)
        c["renewed_write"] += int(verified and kind == "redisclose")
        c["renewed_accepted"] += int(verified and kind == "redisclose" and outcome == "accepted")
    require(c["ask_sent"] <= 1)
    return c


def collect(path, dev, tasks):
    s = report(path, dev)
    manifest = json.loads((path/"manifest.json").read_text())
    require(manifest["study"] == ("intent33" if path.name.endswith("ic33") else "intent31")
            and len(dev) == s["n"] == 12)
    s["pid"] = manifest["pid"]
    s["models"] = manifest["models"]
    s["gpu_seconds"] = json.loads(path.with_name(path.name+"_pool").joinpath("closed.json").read_text())["gpu_seconds"]
    arms = [a for a in s["arms"] if not a.startswith(("fresh_", "clone_"))]
    by = {k: {"all": Counter(), "single": Counter(), "multi": Counter()} for k in arms}
    repeated = Counter()
    with (path/"panel.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            refs = [dict(name=a.name, kwargs=a.kwargs) for a in tasks[row["index"]].actions if a.name in WRITES]
            for arm, e in row["arms"].items():
                z = counts(e, refs, arm not in ("plain", "v30"))
                if arm not in by:
                    repeated.update({k: z[k] for k in ("ticket_fail", "ticket_ok", "writes")})
                    continue
                by[arm]["all"].update(z)
                by[arm]["multi" if len(refs)>1 else "single"].update(z)
    for k, v in by.items():
        require(v["all"]["ok"] == s["arms"][k]["ok"] and v["all"]["writes"] == s["arms"][k]["writes"])
    s["audit"]["repeated"] = repeated
    s["details"] = by
    return s


def main():
    root = Path("results/external_tau_59a200c")
    from .intent_single import study
    cat = load(root)["retail/train"]
    names = sys.argv[1:] or ["ic31"]
    require(all(name in ("ic31", "ic32", "ic33") for name in names))
    print(json.dumps({k: collect(Path("results/dav_live_"+k), study(root, k)["dev"], cat)
                      for k in names}, allow_nan=False))


if __name__ == "__main__":
    main()
