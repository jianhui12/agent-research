"""Terminal, one-check inspection of a reversible recovery transaction.

The pilot prices possible policies on the observable state only. No partially
generated snapshot becomes public. It never calls a tool or executes a repair.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import fsum, isclose

from .exact_belief import ExactBelief
from .joint_actions import recovery_candidates, recover_successors
from .objective import _partition
from .policy import feasible_candidates

EPS = 1e-10


@dataclass(frozen=True)
class Point:
    stage: int
    reach: float
    saved: float  # unconditional, cost-weighted tail if all reaching paths abort


def checkpoints(paths, events, rate):
    """Charge the original failure path, including any later sibling attempts."""
    rows = []
    for mass, _, out, _ in paths:
        n = 0
        for e in out.events:
            if e.outcome != "succeeded":
                break
            if e.version_id != events[n].version_id:
                raise ValueError("order depends on unobserved outcome")
            n += 1
        rows.append((mass, n, out.recovery_spent))
    result = []
    paid = 0.
    for i in range(len(events)+1):
        if i:
            paid += events[i-1].cost
        a = fsum(p for p, n, _ in rows if n >= i)
        b = rate*fsum(p*(cost-paid) for p, n, cost in rows if n >= i)
        if b < -EPS:
            raise ArithmeticError("negative remaining cost")
        result.append(Point(i, a, max(0., b)))
    if not isclose(result[0].reach, 1., abs_tol=EPS) or result[-1].saved > EPS:
        raise ArithmeticError("invalid path mass or endpoint")
    return result


def insert(hull, t):
    """Upper envelope of saved*x - reach. Insert earlier stages last."""
    while hull and t.saved == hull[-1].saved:
        if t.reach > hull[-1].reach:
            return
        hull.pop()
    if hull and t.saved < hull[-1].saved:
        raise ArithmeticError("nonmonotone tail")
    while len(hull) >= 2:
        a, b = hull[-2:]
        if (b.reach-a.reach)*(t.saved-b.saved) < (t.reach-b.reach)*(b.saved-a.saved):
            break
        hull.pop()
    hull.append(t)


def support(hull, reject, fee):
    lo, hi = 0, len(hull)-1
    while lo < hi:
        j = (lo+hi)//2
        u, v = hull[j:j+2]
        if (v.saved-u.saved)*reject >= (v.reach-u.reach)*fee:
            lo = j+1
        else:
            hi = j
    return hull[lo]


def contrast(before, after, config):
    """Coefficients in old loss minus new loss. Common targets cancel."""
    coeff = defaultdict(float)
    offset = 0.
    for sign, snap in ((1, before), (-1, after)):
        usable, blocked = _partition(snap, config)
        for t, v in usable:
            coeff[v] += sign*t.error_loss
        offset += sign*fsum(t.blocked_loss for t in blocked)
    return offset, {v: w for v,w in coeff.items() if w}


def probe(belief, v, graph, coeff, marg, mean, old_ids):
    """Per-label (probability, true gain mass, ablated gain mass).

    For a freshly generated probe only, the ablation zeroes its covariance
    with the affected OLD targets. All prices are evaluated under the true law.
    """
    a = graph.versions[v]
    s, t = a.verifier_sensitivity, a.verifier_specificity
    q = belief.marginal(v)
    f = q*s+(1-q)*(1-t)
    cov = removed = 0.
    for u, w in coeff.items():
        if u == v:
            both = q
        else:
            axes, joint = belief.joint_probabilities((u, v))
            both = float(joint[1,1])
        part = w*(s+t-1)*(both-q*marg[u])
        cov += part
        if v not in old_ids and u in old_ids:
            removed += part
    b = mean*f+cov
    return ((f, b, b-removed), (1-f, mean-b, mean-b+removed))


def plan(state, config):
    """Best ex-ante gains over STOP, at most one verification and one source."""
    if state.recovery_semantics != "transactional":
        raise ValueError("transactional recovery required")
    old = feasible_candidates(state)
    original = state.graph.versions
    budget = state.budgets.verification_remaining
    initial = ExactBelief(state.graph, state.observations)
    targets, blocked = _partition(state, config)
    loss = fsum(t.error_loss*initial.marginal(v) for t,v in targets)
    loss += fsum(t.blocked_loss for t in blocked)
    best = {}
    counts = defaultdict(int)

    def offer(mode, gain, choice, realized=None):
        if mode not in best or gain > best[mode]["rank"]+EPS:
            best[mode] = dict(rank=gain, gain=gain if realized is None else realized,
                              choice=choice)

    offer("direct", 0., ("stop",))
    # A pre-check may choose different sources after each label.
    pre = {v: [(0.,None),(0.,None)] for v in old}
    for src in recovery_candidates(state):
        paths = list(recover_successors(state,src))
        good = [(p,n,o) for p,n,o,_ in paths if o.transaction_status=="committed" and p>0]
        if not good:
            continue
        (p, candidate, out), = good
        counts["sources"] += 1
        grid = checkpoints(paths, out.events, config.lambda_r)
        m = len(grid)-1
        if not isclose(grid[-1].reach, p, abs_tol=EPS):
            raise ArithmeticError("invalid success path")
        cost = grid[0].saved
        graph = candidate.graph
        belief = ExactBelief(graph, state.observations)
        fixed, coeff = contrast(state, candidate, config)
        marg = {v: belief.marginal(v) for v in coeff}
        mean = fixed+fsum(w*marg[v] for v,w in coeff.items())
        offer("direct", p*mean-cost, ("direct",src))
        births = defaultdict(list)
        births[0].extend(old)
        for i,e in enumerate(out.events,1):
            v = e.new_version_id
            if 0 < graph.versions[v].verify_cost <= budget:
                births[i].append(v)
        hull = []
        for i in range(m, -1, -1):
            if i > 0:
                insert(hull,grid[i])
            for v in births[i]:
                fee = config.lambda_v * graph.versions[v].verify_cost
                parts = probe(belief,v,graph,coeff,marg,mean,original)
                if i == 0:
                    for label,(q,b,_) in enumerate(parts):
                        price = p*b-cost*q
                        if price > pre[v][label][0]+EPS:
                            pre[v][label] = (price,src)
                counts["probes"] += 1
                for j,(q,b,approx) in enumerate(parts):
                    # Continue iff this label occurs. The two constant policies
                    # are dominated by never inspecting (direct or STOP).
                    def value(t, y):
                        return -cost+p*y+(1-q)*t.saved-fee*t.reach

                    def action(t):
                        return ("probe",src,v,"fail" if j==0 else "pass",t.stage,m,i)
                    offer("full",value(grid[m],b),action(grid[m]))
                    if i <= 1:
                        offer("source",value(grid[1],b),action(grid[1]))
                    if i:
                        offer("birth",value(grid[i],b),action(grid[i]))
                    t = support(hull,1-q,fee)
                    offer("free",value(t,b),action(t))
                    offer("decorrelated",value(t,approx),action(t),value(t,b))
                    counts["queries"] += 1
                    counts["scan"] += m-max(1,i)+1

    for v,entries in pre.items():
        fee = config.lambda_v*original[v].verify_cost
        offer("before",fsum(z[0] for z in entries)-fee, ("before",v,*(z[1] for z in entries)))

    def merge(name, options):
        # Prefer the simpler benchmark on ties.
        chosen = best["direct"]
        for option in options:
            if option in best and best[option]["rank"] > chosen["rank"]+EPS:
                chosen = best[option]
        best[name] = chosen

    merge("before",["before"])
    merge("full",["full"])
    merge("ends",["before","full"])
    merge("source",["ends","source"])
    merge("birth",["ends","birth"])
    merge("free",["ends","free"])
    merge("decorrelated",["before","decorrelated"])
    if any(item["gain"] > best["free"]["gain"]+1e-8 for item in best.values()):
        raise ArithmeticError("envelope lost a feasible plan")
    return dict(stop_loss=loss, counts=dict(counts), plans=best)
