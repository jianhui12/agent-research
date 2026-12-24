"""按环境种子复核恢复时机实验，输出配对比较与首次提案的描述统计。"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_decoupled import TOP, check, intervals, paired_diagnostics, save


POL = {"Z": "risk_joint_zero", "R": "risk_joint_recover_only",
       "RD": "risk_joint_defer", "F": "risk_joint_adaptive"}
RULE = {"I": "value", "B": "reserve", "IB": "both"}
for family in ("RD", "F"):
    for suffix, rule in RULE.items():
        POL[family+"_"+suffix] = f"timing_{family.lower()}_{rule}"
SHORT = {v: k for k, v in POL.items()}
PAIRS = [(a+"_"+x, a+y) for a in ("RD","F")
         for x,y in (("I",""),("B",""),("IB","_I"),("I","_B"))]
PAIRS += [(a,b) for a in ("RD_I","F_I") for b in ("Z","R")]
PAIRS += [("RD","R"),("F","Z"),("F_I","RD_I")]


def event_ok(e, chosen, limit, rule):
    v,r = e["proposed"],e["fallback"]
    net = e["net_value"]
    check(v["kind"]=="verify" and r["kind"]=="recover" and
          r["version_id"] in e["recovery_sources"], "候选动作不匹配")
    check(max(v["expected_total"], r["expected_total"]) <= limit+1e-9, "超出成本上限")
    check(min(e["gross_evsi"],e["continuation_gap"],e["remaining"],e["next_checks"]) >= -1e-9,
          "负的信息价值、差距或预算")
    check(abs(net-(e["gross_evsi"]-e["continuation_gap"]-e["fee"]))<1e-9 and
          abs(net-(e["immediate_score"]-v["expected_total"]-v["expected_degradation"]))<1e-9,
          "净值分解不一致")
    passes = (rule=="reserve" or net>1e-12) and (rule=="value" or e["next_checks"]>0)
    check(e["rule"]==rule and e["accepted"]==passes and chosen==(v if passes else r),
          "执行与规则不一致")


def inspect(t, a, policy):
    steps=t["steps"]
    actions=[(s["action_kind"],s["version_id"]) for s in steps]+[("stop",None)]
    ds=[s["recovery"]["commit_loss_delta"] for s in steps if s["recovery"] and
        s["recovery"]["transaction_status"]=="committed"]
    for col,value in dict(success=all(z["completed"] and z["correct"] for z in t["targets"]),
                          transaction_commits=len(ds), harmful_commits=sum(x>0 for x in ds),
                          beneficial_commits=sum(x<0 for x in ds),
                          realized_degradation=sum(max(x,0) for x in ds),
                          realized_improvement=sum(max(-x,0) for x in ds)).items():
        check(float(a[col])==value, col)
    for field in ("error_loss","blocked_loss","verification_cost","recovery_cost"):
        check(float(a[field])==t["objective"][field],field)
    metrics=Counter()
    first=None
    for i,d in enumerate([s["decision"] for s in steps]+[t["stop_decision"]]):
        q,p=d["minimum_cost_plan"],d["selected_plan"]
        check(actions[i]==(p["kind"],p["version_id"]), "首动作不一致")
        cap=q["expected_total"]+(0 if policy=="Z" else .1)*(d["baseline_cost"]-q["expected_total"])
        check(abs(cap-d["cost_limit"])<1e-9 and p["expected_total"]<=cap+1e-9, "成本限制")
        e=d.get("timing")
        if e:
            check(q["kind"]=="recover" and "_" in policy,"越界干预")
            rule=RULE[policy.split("_")[1]]
            event_ok(e,p,cap,rule)
            s=steps[i]
            check(abs(s["budget_before"]["verification_remaining"]-e["remaining"]-4*e["fee"])<1e-9,
                  "费用与预算不匹配")
            if e["accepted"]:
                check(s["budget_after"]["verification_remaining"]==e["remaining"]
                      and s["budget_after"]["recovery_remaining"]==s["budget_before"]["recovery_remaining"],
                      "验证后预算不一致")
            if first is None:
                first=(i,e)
            metrics["opportunities"]+=1
            metrics["no_next_check"]+=int(e["next_checks"]==0)
            metrics["positive"]+=int(e["net_value"]>1e-12)
        if q["kind"]=="recover" and p["kind"]=="verify":
            check("_" not in policy or (e and e["accepted"]), "缺少放行依据")
            metrics["deferred"]+=1
            follow=dict(p["continuation"])[steps[i]["observation"]]
            metrics["followed"]+=int(actions[i+1]==(("recover",follow) if follow else ("stop",None)))
    a.update({k:metrics[k] for k in ("opportunities","no_next_check","positive","deferred","followed")})
    return actions,first


def load_run(folder,seed,n):
    def file(ext):
        return folder/f"timing_v094_{n}_seed{seed}.{ext}"
    def key(x):
        return x["topology"],int(x["episode"]),SHORT[x["policy"]]
    m=json.loads(file("manifest.json").read_text())
    check(m["status"]=="complete" and m["seed"]==seed and m["failed_this_run"]==0
          and m["completed_groups"]==m["total_groups"]==2*n and m["record_count"]==20*n
          and file("errors.jsonl").stat().st_size==0,seed)
    rows,paths,events,worlds={},{},{},{}
    with file("csv").open() as f:
        for a in csv.DictReader(f):
            k=key(a)
            check(k not in rows and a["scenario_id"]=="derived_v5_r10_txn" and
                  a["recovery_semantics"]=="transactional",k)
            v,r=float(a["verification_cost"]),float(a["recovery_cost"])
            check(0<=v<=float(a["verification_budget"])==5 and 0<=r<=float(a["recovery_budget"])==10
                  and float(a["lambda_v"])==float(a["lambda_r"])==.25,k)
            check(float(a["total_cost"])==float(a["error_loss"])+float(a["blocked_loss"])+.25*(v+r),k)
            rows[k]=a
    expected={(top,i,p) for top in TOP for i in range(n) for p in POL}
    check(rows.keys()==expected,"配对缺失")
    with file("trace.jsonl").open() as f:
        for line in f:
            t=json.loads(line)
            k=key(t)
            check(k not in paths and all(str(t[j])==rows[k][j] for j in
                  ("scenario_id","environment_seed","graph_seed","planner_seed","stop_reason")),k)
            world=[t[j] for j in ("environment_seed","graph_seed","planner_seed","initial_truth","initial_edges")]
            check(worlds.setdefault(k[:2],world)==world,k)
            paths[k],events[k]=inspect(t,rows[k],k[2])
    check(paths.keys()==expected,"轨迹缺失")
    firsts=[]
    for (top,i,p),a in rows.items():
        check(a["environment_seed"]==rows[TOP[0],i,"Z"]["environment_seed"],"配对种子")
        parent=p.split("_")[0]
        a["changed"]=int(paths[top,i,p]!=paths[top,i,parent])
        if "_" in p:
            check(a["changed"]==int(a["opportunities"]>a["deferred"]), "偏离路径")
            if not a["changed"]:
                check(all(a[c]==rows[top,i,parent][c] for c in
                          ("total_cost","success","harmful_commits","realized_degradation")), "同路径不同结果")
    for top in TOP:
        for i in range(n):
            for par in ("RD","F"):
                first=events[top,i,par+"_I"]
                for suffix in ("B","IB"):
                    alt=events[top,i,par+"_"+suffix]
                    check(bool(first)==bool(alt),"首次触发缺失")
                    if first:
                        check(first[0]==alt[0] and all(first[1][c]==alt[1][c] for c in first[1]
                              if c not in ("accepted","rule")), "共同提案不一致")
                if first:
                    step,e=first
                    check(paths[top,i,par][step]==("verify",e["proposed"]["version_id"]), "母策略未选择该提案")
                    record=dict(seed=seed,topology=top,episode=i,parent=par,step=step+1,
                                positive=int(e["net_value"]>1e-12),last=int(e["next_checks"]==0))
                    for name in ("gross_evsi","continuation_gap","fee","net_value","remaining","next_checks"):
                        record[name]=e[name]
                    for tag in ("","_I","_B","_IB"):
                        record["J"+tag]=float(rows[top,i,par+tag]["total_cost"])
                    firsts.append(record)
    return rows,firsts,m["source_sha256"]


def summarize(runs):
    sizes=[len(r)//(2*len(POL)) for r in runs]
    stats,diffs=[],[]
    for name,tops in (("all",TOP),*((t,[t]) for t in TOP)):
        data={}
        for p in POL:
            def arr(field):
                return np.array([[float(r[t,i,p][field]) for r,n in zip(runs,sizes) for i in range(n)]
                                 for t in tops])
            cost=arr("total_cost")
            data[p]=np.stack([cost,arr("success"),arr("harmful_commits")],axis=-1)
            row=dict(topology=name,policy=p,n=cost.size,J=cost.mean())
            for c in ("success","harmful_commits","transaction_commits","beneficial_commits",
                      "realized_degradation","realized_improvement","verification_cost","recovery_cost",
                      "opportunities","positive","no_next_check","deferred","followed","changed"):
                row[c]=arr(c).sum()
            stats.append(row)
        deltas=[data[x]-data[y] for x,y in PAIRS]
        paired=np.concatenate([x.mean(0)*[1,100,100] for x in deltas],axis=1)
        ci=intervals(paired,sizes)
        for j,(x,y) in enumerate(PAIRS):
            d=deltas[j]
            row=dict(topology=name,contrast=x+"-"+y)
            for k,col in enumerate(("J","success_pp","harm_per100")):
                col_id=3*j+k
                row[col]=paired[:,col_id].mean()
                row[col+"_low"],row[col+"_high"]=ci[:,col_id]
            row.update(paired_diagnostics(d[:,:,0],d[:,:,1]))
            diffs.append(row)
    return stats,diffs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("results"))
    folder=parser.parse_args().folder
    dest=folder/"audit_v094"
    dest.mkdir(exist_ok=True)
    runs,firsts,digests,env={},[],set(),set()
    for seed,n in [(56,50),(59,120),(60,120)]:
        rows,events,digest=load_run(folder,seed,n)
        ids={x["environment_seed"] for x in rows.values()}
        check(not ids.intersection(env) and len(ids)==n,"种子重复")
        env.update(ids)
        digests.add(digest)
        runs[seed]=rows
        firsts.extend(events)
        print(seed,len(rows),"records",len(events),"first proposals")
    check(len(digests)==1,"版本不一致")
    print("source_sha256",digests.pop())
    for tag,seeds in [("dev",[56]),("59",[59]),("60",[60]),("validation",[59,60])]:
        stats,diffs=summarize([runs[s] for s in seeds])
        save(dest/(tag+"_policies.csv"),stats)
        save(dest/(tag+"_contrasts.csv"),diffs)
    if firsts:
        save(dest/"proposals.csv",firsts)


if __name__=="__main__":
    main()
