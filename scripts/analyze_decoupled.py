"""复核 v0.9.3 固定实验。按轨迹逐行读取，不调用模拟器或使用真值选动作。"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

POLICIES = dict(zip(("J", "Z", "V", "R", "VR", "RD", "VRD", "F"), (
    "joint_v1r1", "risk_joint_zero", "risk_joint_verify_only", "risk_joint_recover_only",
    "risk_joint_within", "risk_joint_defer", "risk_joint_within_defer", "risk_joint_adaptive")))
SHORT = {v: k for k, v in POLICIES.items()}
TOP = ("fanout", "random_dag")
CONTRAST = {"Z-J": {"Z": 1, "J": -1}, "R-Z": {"R": 1, "Z": -1},
            "V-Z": {"V": 1, "Z": -1}, "VR-V-R+Z": {"VR": 1, "V": -1, "R": -1, "Z": 1},
            "RD-R": {"RD": 1, "R": -1}, "VRD-VR": {"VRD": 1, "VR": -1},
            "F-VRD": {"F": 1, "VRD": -1}, "F-Z": {"F": 1, "Z": -1},
            "R-F": {"R": 1, "F": -1}}


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def key(x):
    return x["topology"], int(x["episode"]), SHORT[x["policy"]]


def inspect_trace(t, row, p):
    steps = t["steps"]
    acts = [(s["action_kind"], s["version_id"]) for s in steps] + [("stop", None)]
    stats = Counter(verify_changes=0, recovery_changes=0, deferrals=0,
                    early_recoveries=0, planned=0, followed=0)
    commits = []
    for s in steps:
        rec = s["recovery"]
        if rec and rec["transaction_status"] == "committed":
            commits.append(rec["commit_loss_delta"])
    for field, val in (("transaction_commits", len(commits)), ("harmful_commits", sum(x > 0 for x in commits)),
                       ("beneficial_commits", sum(x < 0 for x in commits)),
                       ("realized_degradation", sum(max(0, x) for x in commits)),
                       ("realized_improvement", sum(max(0, -x) for x in commits)),
                       ("risk_stops", int(t["stop_reason"] == "risk_stop")),
                       ("success", int(all(x["completed"] and x["correct"] for x in t["targets"])))):
        check(float(row[field]) == val, (key(t), field))
    if p == "J":
        return acts, stats
    for i, d in enumerate([s["decision"] for s in steps] + [t["stop_decision"]]):
        q, a = d["minimum_cost_plan"], d["selected_plan"]
        action = (a["kind"], a["version_id"])
        where = (key(t), i)
        check(acts[i] == action, where)
        rho = 0 if p == "Z" else .1
        limit = q["expected_total"] + rho*(d["baseline_cost"]-q["expected_total"])
        check(d["parameter"] == rho and abs(d["cost_limit"] - limit) < 1e-9
              and a["expected_total"] <= limit+1e-9, where)
        if p == "Z" or q["kind"] == "stop":
            check(a == q, where)
        if q["kind"] == "verify" and p in ("R", "RD"):
            check(a == q, where)
        if q["kind"] == "recover" and p == "V":
            check(a == q, where)
        if action != (q["kind"], q["version_id"]):
            transition = q["kind"], a["kind"]
            label, allowed = {
                ("verify", "verify"): ("verify_changes", ("V", "VR", "VRD", "F")),
                ("recover", "recover"): ("recovery_changes", ("R", "VR", "RD", "VRD", "F")),
                ("recover", "verify"): ("deferrals", ("RD", "VRD", "F")),
                ("verify", "recover"): ("early_recoveries", ("F",))
            }[transition]
            check(p in allowed, where)
            stats[label] += 1
        if a["kind"] == "verify":
            follow = dict(a["continuation"])[steps[i]["observation"]]
            stats["planned"] += 1
            stats["followed"] += int(acts[i+1] == (("recover", follow) if follow else ("stop", None)))
    return acts, stats


def read_run(folder, seed, n):
    def file(suffix):
        return folder / f"decoupled_v093_{n}_seed{seed}.{suffix}"
    meta = json.loads(file("manifest.json").read_text())
    expected = {(top, i, p) for top in TOP for i in range(n) for p in POLICIES}
    check(meta["seed"] == seed and meta["status"] == "complete" and meta["completed_groups"]
          == meta["total_groups"] == 2*n and meta["record_count"] == len(expected)
          and meta["failed_this_run"] == 0 and file("errors.jsonl").stat().st_size == 0, seed)
    rows, paths, initial = {}, {}, {}
    with file("csv").open() as f:
        for a in csv.DictReader(f):
            k = key(a)
            check(k not in rows and a["scenario_id"] == "derived_v5_r10_txn"
                  and a["recovery_semantics"] == "transactional", k)
            v, r = float(a["verification_cost"]), float(a["recovery_cost"])
            check(0 <= v <= float(a["verification_budget"]) == 5 and
                  0 <= r <= float(a["recovery_budget"]) == 10, k)
            check(float(a["lambda_v"]) == float(a["lambda_r"]) == .25, k)
            cost = float(a["error_loss"])+float(a["blocked_loss"])+.25*(v+r)
            check(float(a["total_cost"]) == cost, k)
            rows[k] = a
    check(rows.keys() == expected, "配对不完整")
    with file("trace.jsonl").open() as f:
        for line in f:
            t = json.loads(line)
            k = key(t)
            a = rows[k]
            check(k not in paths and all(str(t[x]) == a[x] for x in
                  ("environment_seed", "planner_seed", "graph_seed", "scenario_id", "stop_reason")), k)
            init = [t[x] for x in ("environment_seed","planner_seed","graph_seed","initial_truth","initial_edges")]
            check(initial.setdefault(k[:2], init) == init, k)
            path, stats = inspect_trace(t, a, k[-1])
            paths[k] = path
            a.update(stats)
    check(paths.keys() == expected, "轨迹不完整")
    for (top, i, p), a in rows.items():
        ref = (top, i, "Z")
        a["path_diff"] = int(paths[top, i, p] != paths[ref])
        a["stop_diff"] = int(a["stop_reason"] != rows[ref]["stop_reason"])
        a["cost_diff"] = int(float(a["total_cost"]) != float(rows[ref]["total_cost"]))
        a["success_diff"] = int(a["success"] != rows[ref]["success"])
        if not a["path_diff"]:
            for col in ("total_cost","success","harmful_commits","beneficial_commits"):
                check(a[col] == rows[ref][col], (top, i, p, col))
        check(a["environment_seed"] == rows[TOP[0], i, "Z"]["environment_seed"], i)
    return rows, paths, meta["source_sha256"]


def intervals(values, lengths):
    """轴顺序为环境种子簇 × 指标。两个拓扑已在簇内等权平均。"""
    check(len(values) == sum(lengths), "样本维度错误")
    rng = np.random.default_rng(93057)
    # 每轮独立分层抽样，使用重复计数避免复制成多维大数组。
    weights = np.hstack([rng.multinomial(n, np.full(n, 1/n), size=10000) for n in lengths])
    return np.percentile(weights @ values / len(values), [2.5,97.5], axis=0)


def paired_diagnostics(delta, success):
    """输入的每列对应一个环境种子。删一簇时同步删除两个拓扑。"""
    per_cluster = delta.mean(axis=0)
    deleted = ((per_cluster.sum()-per_cluster)/(len(per_cluster)-1)
               if len(per_cluster)>1 else None)
    return dict(cheaper=int((delta<0).sum()), tied=int((delta==0).sum()),
                costlier=int((delta>0).sum()), gained=int((success>0).sum()),
                lost=int((success<0).sum()), min_delta=delta.min(), max_delta=delta.max(),
                leave_one_min=None if deleted is None else deleted.min(),
                leave_one_max=None if deleted is None else deleted.max())


def summarize(runs):
    rows = [r for r in runs.values()]
    lengths = [len(r)//(2*len(POLICIES)) for r in rows]
    def series(p, field, tops):
        return np.array([[float(r[top,i,p][field]) for r,n in zip(rows,lengths) for i in range(n)]
                         for top in tops])
    summaries, differences = [], []
    for group, tops in [("all",TOP), *((t,(t,)) for t in TOP)]:
        data = {}
        for p in POLICIES:
            def val(field):
                return series(p, field, tops)
            cost = val("total_cost")
            success = val("success")
            harm = val("harmful_commits")
            data[p] = np.stack([cost,100*success,100*harm],axis=-1).mean(axis=0)
            a = dict(topology=group,policy=p,n=cost.size,J=cost.mean())
            for col in ("success","harmful_commits","transaction_commits","beneficial_commits",
                        "realized_degradation","realized_improvement","risk_stops","path_diff",
                        "stop_diff","cost_diff","success_diff","verify_changes","recovery_changes","deferrals","early_recoveries",
                        "planned","followed"):
                a[col] = val(col).sum()
            a["harm_pct"] = 100*a["harmful_commits"]/a["transaction_commits"] if a["transaction_commits"] else None
            summaries.append(a)
        effects = np.hstack([sum(w*data[p] for p,w in coeff.items()) for coeff in CONTRAST.values()])
        bounds = intervals(effects, lengths)
        for name, mean, low, high in zip(CONTRAST, effects.mean(0).reshape(-1,3),
                                         bounds[0].reshape(-1,3),bounds[1].reshape(-1,3)):
            a = dict(topology=group,contrast=name)
            for j, col in enumerate(("J","success_pp","harm_per100")):
                a[col],a[col+"_low"],a[col+"_high"] = mean[j], low[j], high[j]
            if len(CONTRAST[name]) == 2:
                def paired(field):
                    return sum(w*series(p,field,tops) for p,w in CONTRAST[name].items())
                a.update(paired_diagnostics(paired("total_cost"), paired("success")))
            differences.append(a)
    return summaries, differences


def save(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k: round(float(v),7) if isinstance(v,np.floating) else v for k,v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("results"))
    folder = parser.parse_args().folder
    runs, sources, env, cases = {}, set(), set(), []
    for seed, n in [(56,50),(57,100),(58,100)]:
        rows, paths, digest = read_run(folder,seed,n)
        sources.add(digest)
        runs[seed] = rows
        ids = {a["environment_seed"] for a in rows.values()}
        check(len(ids) == n and not ids.intersection(env), "环境种子复用")
        env.update(ids)
        if seed == 56:
            for top, ix in zip(TOP, [[10,32,37,42,44],[5,23,37]]):
                for i in ix:
                    for p in POLICIES:
                        a = rows[top,i,p]
                        cases.append(dict(topology=top,episode=i,policy=p,J=a["total_cost"],
                                          success=a["success"],harmful=a["harmful_commits"],
                                          path=" ".join(k+("/"+v if v else "") for k,v in paths[top,i,p])))
    check(len(sources) == 1, "不同批次的源码摘要不一致")
    print("source_sha256",sources.pop(),"environment clusters",len(env))
    dest = folder/"audit_v093"
    dest.mkdir(exist_ok=True)
    save(dest/"cases56.csv",cases)
    for tag, seeds in [("dev",[56]),("57",[57]),("58",[58]),("validation",[57,58])]:
        stats, diffs = summarize({s:runs[s] for s in seeds})
        save(dest/(tag+"_policies.csv"),stats)
        save(dest/(tag+"_contrasts.csv"),diffs)
        print(tag, "J/Z path mismatches",int(stats[0]["path_diff"]),
              "stop reason mismatches",int(stats[0]["stop_diff"]))


if __name__ == "__main__":
    main()
