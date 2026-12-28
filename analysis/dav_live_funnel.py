"""Post-hoc coverage of prerequisites, restricted to reference writes. No inference."""
from pathlib import Path
from collections import Counter
import json
import re

from dav.live_env import load
from dav.live_agent import records
from dav.tau_tasks import WRITES


if __name__=="__main__":
    catalog=load(Path("results/external_tau_59a200c"))
    stats=Counter()
    panel=Path("results/dav_live_h11/panel.jsonl")
    for r in map(json.loads,panel.read_text().splitlines()):
        t=catalog[r['domain']+'/'+r['split']][r['index']]
        actions=[a for a in t.actions if a.name in WRITES]
        if not actions:
            continue
        x=r['arms']['v4']
        h=x['hist']
        e=x["event"]
        stats["reference_write"]+=1
        stats[x["reason"]]+=1
        stats["inline"]+=x["reason"]=="stop" and h[-1][1].strip()!="###STOP###"
        stats["review"]+=bool(e)
        stats["draft"]+=bool(e and e["draft"]["name"] in WRITES)
        stats["alternative"]+=bool(e and e["alt"] and e["alt"]["name"] in WRITES)
        stats["matched_order"]+=any(a["name"]=="get_order_details" and isinstance(obj,dict)
                                    and a["kwargs"].get("order_id") in [g.kwargs.get("order_id") for g in actions]
                                    for a,obj in records(h))
        labels=set()
        for i,(q,b) in enumerate(h[:-1]):
            if q!="agent" or b["name"]=="respond":
                continue
            tool=b["name"]
            bad=h[i+1][1].lower().startswith("error")
            if tool=="get_user_details":
                labels.add("profile_request")
            if tool=="get_order_details":
                labels.add("read_attempt")
                if bad:
                    labels.add("order_error")
                key=str(b["kwargs"].get("order_id",""))
                if not re.fullmatch("#W[0-9]+",key):
                    labels.add("bad_format")
            if tool.startswith("find_user_id_") and not bad:
                labels.add("auth")
        stats.update(labels)
    stats["profile_request"]+=0
    print(json.dumps(stats))
