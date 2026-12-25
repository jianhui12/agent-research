"""Bounds for a stopped V1R1 search and a rolling policy's expected terminal cost."""
from math import fsum, inf

from .joint_actions import recovery_candidates, recovery_source_cost
from .safe_screening import envelope


def free_probe(state, config, v, risks, baseline):
    """No marginal, joint or counterfactual elimination for this verifier."""
    a = state.graph.versions[v]
    lo,hi = sorted((1.-a.verifier_specificity,a.verifier_sensitivity))
    rows = {None:(0.,0.,0.)}
    for u,r in risks.items():
        d = baseline-r.expected_total
        p = r.p_commit
        cost = config.lambda_r*r.expected_recovery_cost
        # Positive part of p * semantic gain given commit - cost. Rollbacks
        # add no positive mass and need not be subtracted from the mixture.
        over = cost/p if p>0 else inf
        pos = fsum(z.probability*max(0.,z.old-z.new-over) for z in r.distribution.pairs)
        rows[u] = d,hi*d-(hi-lo)*pos,lo*d+(hi-lo)*pos
    return envelope(v,config.lambda_v*a.verify_cost,rows)


def floor_cost(state):
    return min((recovery_source_cost(state,u) for u in recovery_candidates(state)),default=inf)


def price(raw, weight):
    # No available recovery means all remaining loss is unavoidable.
    return inf if raw==inf else weight*raw


def prior_to_recovery(no_test, leaf, tests):
    """Relax the order and cost budget, only until the first recovery."""
    bound = no_test
    for _ in tests:
        bound = min(no_test,min(f+(1.-k)*bound+k*leaf for f,k in tests))
    return bound


def terminal_floor(state, config, stop, templates, risks, versions):
    """A lower bound on any policy's future expected objective, ignoring sunk cost."""
    if not risks:
        return dict(leaf=stop,first_floor=stop,floor=stop,rollback_terms=0)
    raw = min(recovery_source_cost(state,u) for u in risks)
    w = config.lambda_r
    old = next(iter(risks.values())).distribution.pairs
    def old_clip(limit):
        return fsum(z.probability*min(z.old,limit) for z in old)
    leaf = old_clip(w*raw)
    first = stop
    terms = 0
    for u,t in templates.items():
        r = risks[u]
        # Remove the rollback contribution from the mixed distribution
        # before clipping the committed loss at its child-specific floor.
        threshold = price(floor_cost(t.candidate),w) if t.candidate is not None else inf
        commit = fsum(z.probability*min(z.new,threshold) for z in r.distribution.pairs)
        commit -= t.p_rollback*old_clip(threshold)
        if abs(fsum(p for p,_ in t.rollback_balances)-t.p_rollback)>1e-10:
            raise ArithmeticError("rollback mass not conserved")
        # Transactional rollback leaves graph and semantic evidence unchanged.
        # If the cheapest source no longer fits, no verification can restore it.
        rollback = fsum(p*(leaf if balance>=raw else stop) for p,balance in t.rollback_balances)
        terms += len(t.rollback_balances)
        first = min(first,w*t.spent+commit+rollback)
    tests = []
    for v in versions:
        art = state.graph.versions[v]
        tests.append((config.lambda_v*art.verify_cost,
                      abs(art.verifier_sensitivity+art.verifier_specificity-1.)))
    floor = prior_to_recovery(first,leaf,tests)
    if not -1e-8<=leaf<=floor+1e-8 or floor>stop+1e-8:
        raise ArithmeticError("inconsistent sequential relaxation")
    return dict(leaf=leaf, first_floor=first, floor=max(0.,floor),rollback_terms=terms)
