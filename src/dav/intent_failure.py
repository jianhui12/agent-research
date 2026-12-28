"""按首次工具错误和实际最远进度定位瓶颈。仅使用已结束的开发面板。"""
from collections import Counter, defaultdict
from pathlib import Path
import json
import re
import sys
from .intent_single import study
from .live_env import load
from .op_policy import lookup, WRITES
from .suffix_audit import observations, require
from .tx_audit import replay

READ = {"get_product_details", "get_user_details", "get_order_details",
        "find_user_id_by_email", "find_user_id_by_name_zip", "list_all_product_types", "calculate"}


def classify(e, refs):
    h, proposals, _, attempts = observations(e)
    uid, _, orders = lookup(h)
    targets = {x.get("order_id") for x in refs if x.get("order_id")}
    target_read = bool(targets & set(orders))
    errors = []
    for i, (q, a) in enumerate(h[:-1]):
        if q != "agent" or h[i+1][0] != "tool":
            continue
        v = h[i+1][1].lower()
        if v.startswith("error"):
            name = a["name"]
            reason = next((word for word in ("not found","invalid","does not exist","not available",
                                             "not pending","not delivered","insufficient","argument")
                           if word in v), "other")
            errors.append((name if name in READ or name in WRITES else "other", reason))
    require(len(errors) == e["errors"])
    trace = e.get("trace", [])
    fired = {x["index"]: x["kind"] for x in trace
             if x["kind"] in ("scope_ask","disclose","redisclose")}
    last = max((i for i,(r,x) in enumerate(h) if r=="agent" and x["name"]=="respond"), default=-1)
    final = "none"
    if last >= 0:
        s = h[last][1]["kwargs"]["content"].lower()
        final = fired.get(last) or next((label for label, pattern in (
            ("verify", r"email|zip|verify your identity"),
            ("order", r"order (?:id|number)|which order"),
            ("authorization", r"confirm|authorize|proceed|permission"),
            ("claimed", r"submitted|processed|completed|issued|successfully|cancelled"),
            ("payment", r"payment|refund|card"),
            ("product", r"size|color|item|product|variant"),
            ("other_question", r"\?")) if re.search(pattern, s)), "other")
    if e["y"]:
        stage = "success"
    elif attempts:
        stage = "write_error" if all(z[2] != "accepted" for z in attempts) else "after_write"
    elif not uid:
        stage = "no_identity"
    elif targets and not target_read:
        stage = "no_target_order"
    elif any(s in ("disclose","redisclose") for s in fired.values()):
        stage = "disclosed_no_write"
    elif proposals:
        stage = "candidate_no_disclosure"
    else:
        stage = "no_candidate"
    counts = dict(stage=Counter([stage]), errors=Counter(k for k,_ in errors),
                  error_reason=Counter(k for _,k in errors), terminal=Counter([e["reason"]]),
                  seen=Counter(identity=int(bool(uid)), any_order=int(bool(orders)),
                               target_order=int(target_read), candidate=int(bool(proposals))))
    if errors:
        counts["first_error"] = Counter([errors[0][0]])
    if not attempts and not e["y"]:
        counts["no_write_last"] = Counter([final])
        counts["no_write_end"] = Counter([e["reason"]])
        if errors:
            counts["no_write_first_error"] = Counter([errors[0][0]])
    return counts


def main(run):
    require(__debug__ and run in ("ic31","ic32","ic33"))
    root = Path("results/external_tau_59a200c")
    rows, arms, info = replay(Path("results/dav_live_"+run), "dev", study(root, run))
    catalog = load(root)["retail/train"]
    data = {}
    for k in ("plain","v30","v31","direct31","actor31","v32","long33","broad33","direct33","v33"):
        if k not in arms:
            continue
        total = defaultdict(Counter)
        for r in rows:
            refs = [x.kwargs for x in catalog[r["index"]].actions if x.name in WRITES]
            for metric, c in classify(r["arms"][k], refs).items():
                total[metric].update(c)
        data[k] = total
    print(json.dumps(dict(ledger=info, arms=data), sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
