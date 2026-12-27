"""Offline validation and paired analysis. Never calls the model."""
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from dav import real_pilot as rp
from dav.evidence_pilot import ARMS, SEEDS, SIZES, choose, make_task

REF = {"raw": "fast", "fresh": "fast", "guard": "fast", "v77_guard": "v77"}


def load_run(d):
    m = json.loads((d / "manifest.json").read_text())
    summary = json.loads((d / "summary.json").read_text())
    data = (d / "episodes.jsonl").read_bytes()
    rows = list(map(json.loads, data.splitlines()))
    kind = m["kind"]
    assert m["status"] == "complete" and not (d / "errors.jsonl").stat().st_size
    assert m["seed"] == SEEDS[kind] and m["config"] == asdict(rp.CFG)
    assert m["completed"] == m["total"] == len(rows) == SIZES[kind]
    assert m["requests"] == sum(len(r["calls"]) for r in rows)
    assert m["gpu_bytes"] > 0 and m["model"] == "qwen3:8b"
    names = [] if kind == "cal" else list(ARMS)
    assert m["arms"] == names and m["records"] == len(rows)*max(1,len(names))
    for i,r in enumerate(rows):
        s,c,meta = make_task(kind, i, m["chosen"])
        for k in meta:
            assert r[k] == json.loads(json.dumps(meta[k]))
        assert list(r["arms"]) == names and r["order"] == names[i%8:] + names[:i%8]
        calls = r["calls"]
        assert len({(x["role"], x["node"], x["index"], x["prompt"], x["seed"]) for x in calls}) == len(calls)
        for j,x in enumerate(calls):
            code = f"{r['case']}|{x['role']}|{x['node']}|{x['index']}"
            assert x["id"] == j and x["seed"] == int(sha256(code.encode()).hexdigest()[:7],16)
            assert x["invalid"] == int(x["value"] is None)
        assert [x["role"] for x in calls[:7]] == ["initial"] * 7
        assert [x["node"] for x in calls[:7]] == [f"D{v}" for v in range(7)]
        oracle = rp.answers(s,meta)
        targets = [t.logical_node_id for t in c.targets]
        orig = {x["node"]: x["value"] for x in calls[:7]}
        def count(values):
            return sum(values[k] != oracle[k] for k in targets)
        assert count(orig) == r["initial_errors"]
        if kind == "cal":
            assert len(calls) == 7 and not r["diagnostics"]
            continue
        assert len(r["diagnostics"]) == 7
        for p in r["diagnostics"]:
            k = p["node"]
            assert p["oracle"] == oracle[k] and p["output"] == orig[k]
            assert p["wrong"] == (p["output"] != oracle[k])
            ins = [orig[t.node_id] for t in rp.parents(s,p["version"])]
            local = rp.expected(meta["specs"][k], ins)
            assert p["local"] == local and p["local_wrong"] == (orig[k] is None or orig[k] != local)
        used = set()
        for u,a in r["arms"].items():
            assert count(a["final"]) == a["errors"] and a["failed"] == int(a["errors"]>0)
            assert a["j"] == 20*a["errors"] + .25*(a["verify"]+a["recover"])
            assert 0 <= a["verify"] <= 5 and 0 <= a["recover"] <= 10 and 0 <= a["ve"] <= 224
            assert len(a["ids"]) == a["verify"] + a["recover"]
            assert all(7 <= z < r["online_calls"] for z in a["ids"])
            assert all(a[k] == sum(calls[z][k] for z in a["ids"]) for k in ("input","output","invalid"))
            used.update(a["ids"])
            pos, vals, alerts = 0, dict(orig), {}
            for e in a["actions"]:
                if e["act"] == "verify":
                    x = calls[a["ids"][pos]]
                    assert x["role"] == "verify" and x["node"] == e["node"]
                    assert e["label"] == (x["value"] or "fail")
                    assert e["wrong"] == (vals[e["node"]] != oracle[e["node"]])
                    if e["label"] == "fail" and not e["invalid"]:
                        alerts[e["v"]] = x["prompt"]
                    pos += 1
                    continue
                gate = e["gate"]
                assert gate["allow"] and e["scope"] == len(gate["closure"])
                assert set(gate["active"]) == set(gate["closure"]).intersection(alerts)
                assert e["prior"] == count(vals)
                for z in a["ids"][pos:pos+int(e["spent"])]:
                    x = calls[z]
                    assert x["role"] == "retry"
                    if e["status"] == "committed":
                        vals[x["node"]] = x["value"]
                pos += int(e["spent"])
                assert e["post"] == count(vals)
            assert pos == len(a["ids"]) and vals == a["final"]
            if u in REF:
                base = r["arms"][REF[u]]
                j = len(a["actions"])
                assert base["actions"][:j] == a["actions"] and base["ids"][:pos] == a["ids"]
                if a["veto"]:
                    e = base["actions"][j]
                    assert e["scope"] > 1 and e["prior"] == a["errors"]
                    assert dict(a["veto"],allow=True) == e["gate"]
                else:
                    assert j == len(base["actions"]) and base["j"] == a["j"]
        assert used == set(range(7,r["online_calls"]))
    if kind == "cal":
        picks,scores = choose(rows)
        assert summary == dict(chosen=picks,score=scores)
    for u in names:
        vals = [r["arms"][u] for r in rows]
        assert summary[u]["n"] == len(rows)
        assert summary[u]["success"] == sum(1-x["failed"] for x in vals)
        assert abs(summary[u]["mean_j"]-np.mean([x["j"] for x in vals])) < 1e-8
    return m,rows,sha256(data).hexdigest()


def classify(gate, checks):
    wrong = [checks[v] for v in gate["active"]]
    if not wrong:
        return "no_alert"
    if all(wrong):
        return "true_only"
    return "mixed" if any(wrong) else "false_only"


def measure(row, name):
    a = row["arms"][name]
    errors = row["initial_errors"]
    checks = {e["v"]:e["wrong"] for e in a["actions"] if e["act"] == "verify"}
    ops = [e for e in a["actions"] if e["act"] == "recover"]
    wide = [e for e in ops if e["scope"] > 1]
    damage = next((e for e in wide if e["post"] > e["prior"]), None)
    lost = int(errors == 0 and a["failed"])
    saved = int(errors > 0 and not a["failed"])
    primary = int(lost and damage is not None and classify(damage["gate"],checks) in ("false_only","mixed"))
    return dict(primary=primary, success=1-a["failed"], saved=saved, lost=lost, j=a["j"],
                errors=a["errors"], calls=len(a["ids"]), verify=a["verify"], rewrite=a["recover"],
                wide=len(wide), ops=len(ops), fixed=sum(e["post"]<e["prior"] for e in ops),
                hurt=sum(e["post"]>e["prior"] for e in ops), veto=int(bool(a["veto"])),
                rolled=sum(e["status"]=="rolled_back" for e in ops),
                secs=row["initial"]["seconds"]+a["planning_s"]+a["seconds"])


def bootstrap(rows):
    groups = defaultdict(list)
    for i,r in enumerate(rows):
        groups[r["tier"],r["topology"]].append(i)
    rng = np.random.default_rng(10161)
    return np.concatenate([rng.choice(g,(10000,len(g))) for g in groups.values()],axis=1)


def paired(values, idx, up):
    x = np.array(values, float)
    delta = x[idx].mean(axis=1)
    sign = x if up else -x
    return [float(x.mean()), *np.quantile(delta,[.025,.975]).tolist(),
            int(sum(sign>0)),int(sum(sign==0)),int(sum(sign<0))]


def random_stop(rows, candidate):
    # Exact stop outcomes from valid fast prefixes. Sample tasks without replacement.
    effects = []
    for r in rows:
        a = r["arms"]["fast"]
        spent = 0
        for e in a["actions"]:
            if e["act"] == "verify":
                spent += 1
            elif e["scope"] == 1:
                spent += e["spent"]
            else:
                ok = int(e["prior"] == 0)
                effects.append([ok-(1-a["failed"]), 20*e["prior"]+.25*spent-a["j"],
                                int(ok and r["initial_errors"]>0)-measure(r,"fast")["saved"],
                                int(not ok and r["initial_errors"]==0)-measure(r,"fast")["lost"]])
                break
    m = len(effects)
    k = sum(bool(r["arms"][candidate]["veto"]) for r in rows)
    assert 0 <= k <= m
    sim = np.zeros((10000,4))
    if k:
        rng = np.random.default_rng(10161)
        samples = rng.random((len(sim),m)).argsort(axis=1)[:,:k]
        sim = np.asarray(effects)[samples].sum(axis=1)
    sim[:,1] /= len(rows)
    return dict(eligible=m,stops=k,mean=sim.mean(0).tolist(),
                low=np.quantile(sim,.025,axis=0).tolist(), high=np.quantile(sim,.975,axis=0).tolist())


def operation_audit(rows, name):
    """Exploratory event counts. Alert association is not causal attribution."""
    groups = defaultdict(Counter)
    repeat = Counter()
    examples = []
    for r in rows:
        a = r["arms"][name]
        seen = set()
        checks = {}
        pos = 0
        for e in a["actions"]:
            if e["act"] == "verify":
                x = r["calls"][a["ids"][pos]]
                pos += 1
                checks[e["v"]] = e["wrong"]
                if x["value"] == "fail":
                    key = ("same" if x["prompt"] in seen else "new") + ("_true" if e["wrong"] else "_false")
                    repeat[key] += 1
                    seen.add(x["prompt"])
                continue
            pos += int(e["spent"])
            cat = "single" if e["scope"] == 1 else "wide"
            g = e["gate"]
            label = classify(g,checks)
            movement = ("help" if e["post"] < e["prior"] else
                        "harm" if e["post"] > e["prior"] else "same")
            groups[cat][movement] += 1
            groups[cat][label] += 1
            if label in ("mixed","false_only"):
                groups[cat]["fp_"+movement] += 1
            if movement != "same":
                examples.append(dict(ep=r["episode"],tier=r["tier"],src=e["node"],
                           scope=e["scope"],label=label,
                           errors=[r["initial_errors"],e["prior"],e["post"],a["errors"]]))
    return dict(events={k:dict(v) for k,v in groups.items()},alerts=dict(repeat),changes=examples)


def analyze(m,rows):
    idx = bootstrap(rows)
    out = dict(n=len(rows),seed=m["seed"],arms={},comparisons={},cuts={},tiers={})
    scores = {u:[measure(r,u) for r in rows] for u in ARMS}
    for u, vals in scores.items():
        d = {k:sum(v[k] for v in vals) for k in vals[0] if k not in ("secs","j")}
        d.update(j=float(np.mean([v["j"] for v in vals])),
                 p95=float(np.quantile([v["secs"] for v in vals],.95)))
        online = [e for r in rows for e in r["arms"][u]["actions"] if e["act"]=="verify" and not e["invalid"]]
        d["checks"] = [sum(e["label"]==lab and e["wrong"]==wrong for e in online)
                       for wrong in (True,False) for lab in ("fail","pass")]
        out["arms"][u] = d
    for u,b in [("guard","fast"),("guard","none"),("guard","local"),("raw","fast"),
                ("fresh","raw"),("guard","fresh"),("v77_guard","v77"),("guard","v77")]:
        pairs = list(zip(scores[u],scores[b]))
        d = {k:paired([x[k]-y[k] for x,y in pairs],idx,k in ("success","saved"))
             for k in ("primary","success","saved","lost","j","calls","errors")}
        d.update(missed=sum(y["saved"] and not x["saved"] for x,y in pairs),
                 preserved=sum(y["saved"] and x["saved"] for x,y in pairs),
                 protected=sum(y["lost"] and not x["lost"] for x,y in pairs))
        out["comparisons"][u+"-"+b] = d
    for u,b in REF.items():
        events = []
        for r in rows:
            a = r["arms"][u]
            g = a["veto"]
            if g is None:
                continue
            j = len(a["actions"])
            base = r["arms"][b]
            e = base["actions"][j]
            checks = {t["v"]:t["wrong"] for t in a["actions"] if t["act"]=="verify"}
            events.append(dict(ep=r["episode"],tier=r["tier"],topology=r["topology"],
                               reason=classify(g,checks),src=e["node"],scope=e["scope"],
                               support=[len(g[k]) for k in ("active","fresh","frontier","targets")],
                               errors=[r["initial_errors"],e["prior"],e["post"],base["errors"]],
                               delta_j=a["j"]-base["j"]))
        out["cuts"][u] = events
    for tier in sorted({r["tier"] for r in rows}):
        ii = [i for i,r in enumerate(rows) if r["tier"]==tier]
        out["tiers"][tier] = dict(n=len(ii),
            initial=[sum(rows[i]["initial_errors"]==e for i in ii) for e in range(4)],
            success={u:sum(scores[u][i]["success"] for i in ii) for u in ARMS},
            veto=sum(scores["guard"][i]["veto"] for i in ii))
    pts = [p for r in rows for p in r["diagnostics"]]
    valid = [p for p in pts if p["valid_input"]]
    def matrix(items,k):
        return [sum(p[k]==w and p["verify"]==v for p in items)
                for w in (True,False) for v in ("fail","pass")]
    pure = [p for p in valid if p["exposed"] and not p["local_wrong"] and p["wrong"]]
    out.update(local=matrix(valid,"local_wrong"), full=matrix(pts,"wrong"),
               pure=[len(pure),sum(p["verify"]=="pass" for p in pure)],
               random=random_stop(rows,"guard"))
    calls = [x for r in rows for x in r["calls"]]
    out["timing"] = dict(elapsed=m["elapsed_s"], startup=m["startup_s"], n_calls=len(calls),
                  online=sum(r["online_calls"] for r in rows),invalid=sum(x["invalid"] for x in calls),
                  tokens=sum(x["input"]+x["output"] for x in calls),
                  online_s=sum(r["online_s"] for r in rows),seconds=sum(r["seconds"] for r in rows),
                  p95=float(np.quantile([r["seconds"] for r in rows],.95)))
    out["operations"] = {u:operation_audit(rows,u) for u in ("fast","guard","v77","v77_guard","local")}
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run with assertions enabled")
    m,rows,_ = load_run(Path(sys.argv[1]))
    if m["kind"] == "dev":
        cal,items,h = load_run(Path(sys.argv[2]))
        assert cal["kind"] == "cal" and h == m["cal_sha256"] and choose(items)[0] == m["chosen"]
        assert all(cal[k]==m[k] for k in ("commit","digest","image","config"))
    assert m["kind"] != "cal"
    print(json.dumps(analyze(m,rows),allow_nan=False))
