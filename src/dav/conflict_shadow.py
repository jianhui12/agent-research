"""固定历史上的影子解析。只评估紧邻答复，禁止改写后续得分。"""
from collections import Counter
import json
from pathlib import Path
from .conflict_sample import study
from .conflict_profile import matched
from .conflict_choice import question,select
from .conflict_preference import recover
from .live_env import load
from .op_policy import WRITES
from .suffix_audit import require
from .tx_audit import replay


def main():
    root = Path("results/external_tau_59a200c")
    rows,arms,info = replay(Path("results/dav_live_mc35"),"dev",study(root,"mc35"))
    cat = load(root)["retail/train"]
    c = Counter()
    for row in rows:
        e = row["arms"][arms[-1]]
        h = e["hist"]
        for x in e["trace"]:
            if x["kind"]!="conflict" or x["index"]+1>=len(h):
                continue
            i = x["index"]
            p, = [z for z in e["trace"] if z["kind"]=="panel" and z["index"]==i]
            q = question(h[:i],p["pool"],matched)
            require(q and q["ask"]==h[i][1] and h[i+1][0]=="customer")
            prior = select(q,h[i+1][1])
            b,why = recover(h[:i+2],dict(q,index=i))
            target, = [dict(name=a.name,kwargs=a.kwargs) for a in cat[row["index"]].actions if a.name in WRITES]
            c.update(replies=1, previous=int(prior is not None), now=int(b is not None),
                     correct=int(b==target), outside=int(b is not None and b not in p["pool"]),
                     outside_correct=int(b==target and b not in p["pool"]))
            c["reason_"+why] += 1
    print(json.dumps(dict(ledger=info,shadow=c),sort_keys=True))


if __name__ == "__main__":
    main()
