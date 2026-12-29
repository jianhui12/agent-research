"""锁定日志后的补充分析。统计首次分歧恰好为同一交易的不同问法时的答复。"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from .link_events import _issued
from .suffix_audit import observations, require

CONFIG = {"lattice47": ("v47","v46","e7d1685"), "field48": ("v48","v47","a888b38"),
          "closure49": ("v49","v47","8bd20da")}


def first_form(x, y, left, right):
    i=next((j for j,(a,b) in enumerate(zip(x,y)) if a!=b),None)
    if i is None or i not in left or i not in right:
        return None
    a,b=left[i],right[i]
    if (a["token"]!=b["token"] or a["t"]["scope"]!=b["t"]["scope"]
            or a["renewed"]!=b["renewed"] or a["t"].get("form")==b["t"].get("form")):
        return None
    return i


def holm(values):
    ordered=sorted(values,key=values.get)
    high=0.
    result={}
    for j,k in enumerate(ordered):
        require(0<=values[k]<=1)
        high=max(high,min(1.,values[k]*(len(ordered)-j)))
        result[k]=high
    return result


def effects(e):
    h,c,_,attempts=observations(e)
    z=_issued(e,h,c)
    accepted=sum(status=="accepted" for _,_,status in attempts)
    require(accepted<=1 and e["y"]<=accepted)
    # 本研究仅使用原审计中确认 score==strict 的臂和每题唯一目标的独立面板。
    s=Counter(n=1,strict=int(e["y"]),extra=accepted-int(e["y"]))
    if s["extra"]:
        pos,= [j for j,(r,a) in enumerate(h) if r=="agent" and
               any(v["t"]["action"]==a for v in z.values() if v["approved"])]
        later=" ".join(x for r,x in h[pos+1:] if r=="customer").casefold()
        late=bool(re.search(r"\b(?:correction|instead|actually|also (?:like|want))\b",later))
        s["late_cue"]=int(late)
    return h,z,s


def compare(data, arm, ref):
    x,l,a=data[arm]
    y,r,b=data[ref]
    i=first_form(x,y,l,r)
    tag="same_scope" if i is not None else "identical" if x==y else "other"
    diff=a["strict"]-b["strict"]
    result=Counter(n=1,win=int(diff>0),loss=int(diff<0),tie=int(diff==0))
    for side,s,issued in [("new",a,l),("base",b,r)]:
        for metric in ("strict","extra","late_cue"):
            result[side+"_"+metric]=s[metric]
        if i is not None:
            result[side+"_approved"]=int(issued[i]["approved"])
            result[side+"_stop"]=int(issued[i]["stop"])
            result[side+"_yes_stop"]=int(issued[i]["yes_stop"])
    return tag,result


def compute():
    raw=Path("results")
    stats={}
    pvalues={}
    for name,(arm,ref,version) in CONFIG.items():
        path=raw/("dav_live_"+name)
        require((raw/("dav_live_"+name+"_pool")/"closed.json").is_file())
        source=json.loads((raw/f"dav_live_{name}.audit_{version}.json").read_text())
        ledger=source["ledger"]
        require(ledger["study"]==name and source["target"]==arm and ledger["sha"].startswith(version))
        pvalues[name]=source["pairs"][ref]["strict"]["p"]
        comparisons=[(arm,ref),(arm,"freeze"+arm[1:])]
        if name=="closure49":
            comparisons.extend([("direct49","v48"),("v49","direct49"),("v49","v48")])
        focus=sorted(set(k for pair in comparisons for k in pair))
        stages=defaultdict(lambda:defaultdict(Counter))
        counts=defaultdict(Counter)
        digest=sha256()
        with (path/"panel.jsonl").open("rb") as stream:
            for i,line in enumerate(stream):
                digest.update(line)
                row=json.loads(line)
                require(row["index"]==i)
                data={a:effects(row["arms"][a]) for a in focus}
                for a,(_,_,s) in data.items():
                    counts[a].update(s)
                for a,b in comparisons:
                    group,c=compare(data,a,b)
                    stages[a+"-"+b][group].update(c)
        require(digest.hexdigest()==ledger["sha256"])
        for a in focus:
            prev=source["arms"][a]
            require(counts[a]["n"]==source["n"]==192 and counts[a]["strict"]==prev["strict"]==prev["score"])
            require(counts[a]["extra"]==prev["extra_effects_users"]==prev["extra_effects"])
        for a,b in comparisons:
            total=sum(stages[a+"-"+b].values(),Counter())
            require(total["n"]==192 and total["win"]-total["loss"]==counts[a]["strict"]-counts[b]["strict"])
            if a==arm:
                require([total[k] for k in ("win","tie","loss")]==source["pairs"][b]["strict"]["wtl"])
        stats[name]=dict(raw_sha256=ledger["sha256"],arms=counts,comparisons=stages)
    return dict(primary=pvalues,holm=holm(pvalues),studies=stats)


if __name__=="__main__":
    print(json.dumps(compute(),sort_keys=True,separators=(",",":"),allow_nan=False))
