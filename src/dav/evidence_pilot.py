"""Real-model evidence gates. Eligibility sees only executed and observed versions."""
from functools import partial
import random
from time import monotonic

import networkx as nx

from . import real_pilot as rp

ARMS = ("none", "local", "fast", "v77", "raw", "fresh", "guard", "v77_guard")
CANDIDATES = ("easy", "anchor", "leaf", "bridge")
SEEDS = {"smoke": 19101, "cal": 10131, "dev": 10161}
SIZES = {"smoke": 2, "cal": 16, "dev": 48}


def signature(s, v, meta):
    x = s.graph.versions[v]
    args = [a.value for a in rp.parents(s, v)]
    expr = rp.expression(meta["specs"][x.node_id], args)
    # Model, schema, and template are fixed within this episode.
    return rp.prompt("verify", expr, x.value)


def support(mode, graph, source, targets, observations):
    """Graph uses current version ids. Observations are (version, content) FAILs."""
    closure = {source} | nx.descendants(graph, source)
    needed = sorted(closure.intersection(targets))
    if not needed:
        raise ValueError("source reaches no terminal")
    spent = {key for v, key in observations if v not in graph}
    live = [(v, key) for v, key in observations if v in closure]
    unique = {}
    for v, key in live:
        if key not in spent:
            unique.setdefault(key, v)
    fresh = set(unique.values())
    frontier = sorted(v for v in fresh if not nx.descendants(graph, v).intersection(fresh))
    # The current pilot only uses rooted single-parent trees.
    if any(graph.in_degree(v) > 1 for v in closure):
        raise ValueError("path rule requires a single parent")
    permits = {"off": True, "raw": bool(live), "fresh": bool(fresh),
               "guard": len(frontier) >= len(needed)}
    allow = permits[mode] or len(closure) == 1
    return dict(source=source, closure=sorted(closure), targets=needed,
                active=[v for v, _ in live], fresh=sorted(fresh),
                frontier=frontier, allow=allow)


def review(mode, s, v, targets, events, meta):
    now = rp.current(s)
    graph = s.graph.graph.subgraph(list(now.values())).copy()
    alerts = [(e["v"], signature(s, e["v"], meta)) for e in events
              if e["act"] == "verify" and not e["invalid"] and e["label"] == "fail"]
    return support(mode, graph, v, [now[k] for k in targets], alerts)


def schedule(kind, ep, chosen=()):
    if not 0 <= ep < SIZES[kind]:
        raise ValueError("episode out of range")
    if kind == "cal":
        return CANDIDATES[(ep // 2) % 4]
    if kind == "smoke":
        return ("anchor", "leaf")[ep]
    if len(chosen) != 3 or chosen[0] != "anchor" or len(set(chosen)) != 3:
        raise ValueError("invalid calibration")
    return chosen[(ep // 2) % 3] if ep < 36 else ("mid", "hard")[(ep // 2) % 2]


def choose(rows):
    if len(rows) != 16:
        raise ValueError("incomplete calibration")
    score = {}
    for tier in CANDIDATES:
        errors = [r["initial_errors"] for r in rows if r["tier"] == tier]
        assert len(errors) == 4
        s, p = errors.count(0), sum(0 < x < 3 for x in errors)
        score[tier] = dict(all_ok=s, partial=p, all_wrong=4-s-p, score=2*min(s,p)+p)
    options = [x for x in CANDIDATES if x != "anchor"]
    options.sort(key=lambda x: -score[x]["score"])
    return ["anchor", *options[:2]], score


def make_task(kind, ep, chosen=()):
    return draw_task(SEEDS[kind],ep,schedule(kind,ep,chosen))


def draw_task(seed, ep, tier):
    s, c, meta = rp.task(seed, ep)
    rng = random.Random(meta["case"])
    # root lower/upper factor ranges, maximum additive offset
    roots = {"easy": (5,24,2,5,19), "anchor": (11,49,2,9,49),
             "leaf": (5,24,2,5,19), "bridge": (11,59,3,12,49),
             "mid": (17,99,11,29,49), "hard": (101,599,23,99,49)}
    a,b,d,e,h = roots[tier]
    specs = {"D0": (rng.randint(a,b), rng.randint(d,e), rng.randint(1,h))}
    for i in range(1,7):
        mult, add = {"easy": (2,19), "anchor": (2,39),
                     "leaf": (3,79) if i>=4 else (2,19), "bridge": (3,49),
                     "mid": (3,99), "hard": (4,399)}[tier]
        specs[f"D{i}"] = (None, rng.randint(1,mult), rng.randint(1,add))
    meta.pop("level")
    meta.update(specs=specs, tier=tier)
    return s, c, meta


def episode(kind, ep, backend, chosen=()):
    start = monotonic()
    s,c,meta = make_task(kind, ep, chosen)
    book = rp.Calls(backend, meta["case"])
    rp.fill(s, meta, book)
    initial = book.metrics(book.log)
    order = () if kind == "cal" else ARMS[ep%len(ARMS):] + ARMS[:ep%len(ARMS)]
    paths = {}
    for name in order:
        parent = {"raw":"fast", "fresh":"fast", "guard":"fast", "v77_guard":"v77"}.get(name,name)
        mode = "guard" if name == "v77_guard" else name if name in ("raw","fresh","guard") else "off"
        paths[name] = rp.execute(parent,s,c,meta,book,review=partial(review,mode))
    online_n = len(book.cache)
    online_s = monotonic()-start
    correct = rp.answers(s,meta)
    errors = sum(s.graph.get_current_version(t.logical_node_id).value != correct[t.logical_node_id]
                 for t in c.targets)
    arms = {u:rp.grade(paths[u][0],c,paths[u][1],correct) for u in ARMS if u in paths}
    points = [] if kind == "cal" else rp.diagnostics(s,meta,book,correct)
    return dict(**meta, initial=initial, initial_errors=errors, order=order, arms=arms,
                diagnostics=points, calls=list(book.cache.values()), online_calls=online_n,
                online_s=online_s, seconds=monotonic()-start)
