"""定位多候选入口。在已关闭面板上检查公开回执格式，不使用参考或客户脚本。"""
from collections import Counter
from pathlib import Path
import sys
import json

from .conflict_sample import study
from .op_policy import lookup, account, records, action
from .tx_audit import replay


def entry(h):
    uid, profile, orders = lookup(h)
    if not uid:
        return "no_identity"
    if not orders:
        return "no_order"
    if profile:
        return "echoed"
    asked = action("get_user_details",user_id=uid)
    same = [r for a,r in records(h) if a==asked and isinstance(r,dict)]
    if not same:
        return "no_profile"
    if any("user_id" in r and r["user_id"] != uid for r in same):
        return "mismatch"
    if (account(h) == same[-1] and "user_id" not in same[-1]
            and set(orders) <= set(same[-1].get("orders", []))):
        return "matched_no_echo"
    return "other"


def main(name):
    root = Path("results/external_tau_59a200c")
    rows, arms, info = replay(Path("results/dav_live_"+name),"dev",study(root,name))
    out, active = Counter(), Counter()
    for r in rows:
        for k in (arms[-1],"v33"):
            e = r["arms"][k]
            h = e["hist"]
            out[k+"_"+entry(h)] += 1
            fired = [x for x in e["trace"] if x["kind"]=="panel"]
            active[k+"_users"] += int(bool(fired))
            active[k+"_points"] += len(fired)
            active[k+"_calls"] += e["review"]
            sides = {entry(h[:j]) for j,(role,a) in enumerate(h) if role=="agent"}
            for case in ("matched_no_echo","echoed","mismatch"):
                active[k+"_ever_"+case] += int(case in sides)
    print(json.dumps(dict(ledger=info, terminal=out, active=active)))


if __name__ == "__main__":
    main(sys.argv[1])
