"""Reconstruct the stopping gates on existing prefixes, without new model calls."""
from collections import Counter
from pathlib import Path
import json
import sys

import networkx as nx

from dav.evidence_pilot import support
from dav import real_pilot as rp


def replay(r, name, mode):
    a = r["arms"][name]
    # Same topology builder and graph seed in both pilots. Read only version
    # identity, dependency edges and prompts before the proposed transaction.
    s, c, _ = rp.task(0, r["case"])
    parents = [(s.graph.versions[v].node_id, s.graph.versions[w].node_id)
               for v,w in s.graph.graph.edges()]
    pending = []
    pos = 0
    for i,e in enumerate(a["actions"]):
        if e["act"] == "verify":
            x = r["calls"][a["ids"][pos]]
            assert x["role"] == "verify" and x["value"] == (None if e["invalid"] else e["label"])
            if x["value"] == "fail":
                pending.append((e["v"], x["prompt"]))
            pos += 1
            continue
        live = e["before"]
        g = nx.DiGraph()
        g.add_nodes_from(live.values())
        g.add_edges_from((live[u],live[v]) for u,v in parents)
        targets = [live[t.logical_node_id] for t in c.targets]
        gate = support(mode,g,e["v"],targets,pending)
        if "gate" in e:
            assert dict(gate,allow=True) == e["gate"]
        assert len(gate["closure"]) == e["scope"]
        if not gate["allow"]:
            return i, gate, pos
        pos += int(e["spent"])
    assert pos == len(a["ids"])
    return len(a["actions"]), None, pos


def evaluate(rows, name, mode, candidate=None):
    result = Counter()
    cuts = []
    for r in rows:
        i,gate,pos = replay(r,name,mode)
        a = r["arms"][name]
        initial = r["arms"]["none"]["errors"]
        errors = a["actions"][i]["prior"] if gate else a["errors"]
        j = errors*20 + pos*.25
        if candidate is not None:
            cand = r["arms"][candidate]
            assert gate == cand["veto"] and j == cand["j"] and errors == cand["errors"]
        result["success"] += int(errors == 0)
        result["saved"] += int(initial > 0 and errors == 0)
        result["lost"] += int(initial == 0 and errors > 0)
        result["missed"] += int(initial > 0 and not a["failed"] and errors > 0)
        result["cost"] += j
        if gate:
            checks = {t["v"]:t["wrong"] for t in a["actions"][:i] if t["act"] == "verify"}
            cuts.append(dict(ep=r["episode"],initial=initial,stop=errors,base=a["errors"],
                             warnings=[checks[v] for v in gate["active"]],
                             active=len(gate["active"]),fresh=len(gate["fresh"]),
                             frontier=len(gate["frontier"]),targets=len(gate["targets"])))
    return dict(**result, n=len(rows), cuts=cuts)


def main(d):
    m = json.loads((d/"manifest.json").read_text())
    rows = list(map(json.loads,(d/"episodes.jsonl").read_text().splitlines()))
    assert m["status"] == "complete" and len(rows)==m["total"]==m["completed"]
    assert not (d/"errors.jsonl").stat().st_size
    pilot = m["revision"]=="0.10.0"
    if pilot:
        assert m["seed"]==10061 and len(rows)==36
    else:
        assert m["revision"]=="0.10.1" and m["kind"] in ("smoke","dev")
    out = {}
    for name,mode,label in (("fast","raw","raw"),("fast","fresh","fresh"),
                            ("fast","guard","guard"),("v77","guard","v77_guard")):
        out[label] = evaluate(rows,name,mode,None if pilot else label)
    return out


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    print(json.dumps(main(Path(sys.argv[1]))))
