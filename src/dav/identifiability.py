"""Partial identification of binary verification value in a terminal transaction."""
from collections import defaultdict
from math import fsum

import numpy as np

from .exact_belief import ExactBelief
from .joint_actions import recover_successors, recovery_candidates
from .policy import feasible_candidates
from .prefix_inspection import checkpoints, contrast, insert, support, probe

MODES = ("direct", "independent", "box", "mass", "strata", "separator", "joint")
BOUNDS = ("box", "mass", "strata")
EPS = 1e-10


def tail_bounds(distribution, pi):
    """Sharp E[L Z] range for a binary Z with mass pi. Split boundary atoms."""
    items = sorted(distribution.items())

    def fill(rows):
        left = pi
        value = 0.
        for loss, mass in rows:
            used = min(left, mass)
            value += used * loss
            left -= used
            if left <= 0:
                break
        if left > 1e-8:
            raise ArithmeticError("missing mass")
        return value
    return fill(items), fill(reversed(items))


def conditional(law, z_mass, assume_independent):
    """Integrate over S before choosing, never expose S to the policy."""
    lo = hi = 0.
    for key, row in law.items():
        mass, event = z_mass[key]
        if abs(sum(row.values()) - mass) > 1e-8:
            raise ArithmeticError("different separator marginals")
        if mass <= 0:
            continue
        if assume_independent:
            a = b = fsum(k*w for k,w in row.items())*event/mass
        else:
            a, b = tail_bounds(row, event)
        lo += a
        hi += b
    return lo, hi


def _loss_law(belief, weights, boundary):
    axes, joint = belief.joint_probabilities((*boundary, *weights))
    out = defaultdict(lambda: defaultdict(float))
    for bits, w in np.ndenumerate(joint):
        if w:
            key = tuple(bits[axes.index(s)] for s in boundary)
            loss = fsum(k*bits[axes.index(v)] for v,k in weights.items())
            out[key][loss] += float(w)
    return out


def _indicator(belief, v, boundary):
    axes, joint = belief.joint_probabilities((*boundary, v))
    out = defaultdict(lambda: [0.,0.])
    for bits, w in np.ndenumerate(joint):
        if w:
            key = tuple(bits[axes.index(s)] for s in boundary)
            out[key][0] += float(w)
            out[key][1] += float(w)*bits[axes.index(v)]
    return out


def _shared_parents(graph, fresh):
    return tuple(sorted({u for v in fresh for u in graph.graph.predecessors(v) if u not in fresh}))


def _pair(belief, v, u):
    if v == u:
        return belief.marginal(v)
    return float(belief.joint_probabilities((v,u))[1][1,1])


class Moments:
    """Queries for limited modes never request old-exclusive AND new-exclusive variables."""
    def __init__(self, state, candidate, out, config, mode):
        self.mode = mode
        self.graph = candidate.graph
        self.old = set(out.replacements)
        self.new = set(out.replacements.values())
        self.boundary = _shared_parents(self.graph,self.new)
        self.belief = ExactBelief(self.graph,state.observations)
        self.fixed,self.coeff = contrast(state,candidate,config)
        self.marg = {v:self.belief.marginal(v) for v in self.coeff}
        self.mean = self.fixed+fsum(w*self.marg[v] for v,w in self.coeff.items())
        self.cache = {}

    def estimate(self, v):
        """(fail probability, lower and upper E[D 1_fail])."""
        a = self.graph.versions[v]
        pi = self.belief.marginal(v)
        j = a.verifier_sensitivity+a.verifier_specificity-1.
        q = 1.-a.verifier_specificity+j*pi
        if self.mode == "joint":
            # Separate exact reference, queried only after restricted plans are fixed.
            _,b,_ = probe(self.belief,v,self.graph,self.coeff,self.marg,self.mean,self.old)[0]
            return q,b,b
        opposite = self.old if v in self.new else self.new if v in self.old else set()
        sign = 1. if v in self.new else -1.
        weights = {u:sign*w for u,w in self.coeff.items() if u in opposite}
        if any(w<0 for w in weights.values()):
            raise ValueError("inconsistent old/new losses")
        known = self.fixed*pi + fsum(w*_pair(self.belief,v,u)
                                    for u,w in self.coeff.items() if u not in opposite)
        base = (1-a.verifier_specificity)*self.mean+j*known
        if not weights or j == 0:
            return q,base,base
        if self.mode == "independent":
            l = h = pi*fsum(w*self.marg[u] for u,w in weights.items())
        elif self.mode == "box":
            l = fsum(w*max(0.,pi+self.marg[u]-1.) for u,w in weights.items())
            h = fsum(w*min(pi,self.marg[u]) for u,w in weights.items())
        else:
            boundary = () if self.mode == "mass" else self.boundary
            if sign not in self.cache:
                self.cache[sign] = _loss_law(self.belief,weights,boundary)
            l,h = conditional(self.cache[sign],_indicator(self.belief,v,boundary),
                              self.mode=="separator")
        x,y = base+sign*j*l,base+sign*j*h
        return q,min(x,y),max(x,y)


def pre_bounds(x, y):
    """Fail and pass from (source, direct gain, fail low, fail high)."""
    u,d,l,r = x
    v,g,a,b = y
    return (d,d) if u==v else (l+g-b, r+g-a)


def solve(state, config, mode):
    if state.recovery_semantics != "transactional" or mode not in MODES:
        raise ValueError("unknown mode or non-transactional recovery")
    # Public policy data are complete contingent plans, not labels chosen by an oracle.
    options = {("stop",):(0.,0.)}
    prices = {}
    pre = defaultdict(list)
    old = feasible_candidates(state)
    for u in recovery_candidates(state):
        paths = list(recover_successors(state,u))
        win = [(p,t,r) for p,t,r,_ in paths if p and r.transaction_status=="committed"]
        if not win:
            continue
        (p,after,r), = win
        table = Moments(state,after,r,config,mode)
        grid = checkpoints(paths,r.events,config.lambda_r)
        cost = grid[0].saved
        d = p*table.mean-cost
        options["direct",u]=(d,d)
        if mode == "direct":
            continue
        births = defaultdict(list)
        births[0].extend(old)
        for i,e in enumerate(r.events,1):
            v = e.new_version_id
            if 0 < table.graph.versions[v].verify_cost <= state.budgets.verification_remaining:
                births[i].append(v)
        hull = []
        for i in range(len(r.events),-1,-1):
            if i:
                insert(hull,grid[i])
            for v in births[i]:
                q,l,h = table.estimate(v)
                prices[u,v] = (p*l,p*h)
                fee = config.lambda_v*table.graph.versions[v].verify_cost
                if not i:
                    pre[v].append((u,d,p*l-cost*q,p*h-cost*q))
                for label,mass,a,b in (("fail",q,l,h),("pass",1-q,table.mean-h,table.mean-l)):
                    # One maximizing checkpoint for both endpoints of each fixed direction.
                    pt = support(hull,1-mass,fee)
                    fixed = -cost+(1-mass)*pt.saved-fee*pt.reach
                    options["probe",u,v,label,pt.stage] = (fixed+p*a,fixed+p*b)
    for v,rows in pre.items():
        rows.append((None,0.,0.,0.))
        fee = config.lambda_v*state.graph.versions[v].verify_cost
        for x in rows:
            for y in rows:
                l,h = pre_bounds(x,y)
                options["before",v,x[0],y[0]] = (l-fee,h-fee)
    # Tie preference: no check, then pre-check, then staging.
    lower = max(a for a,b in options.values())
    rank = {"stop":0,"direct":1,"before":2,"probe":3}
    choice = min((k for k,(a,b) in options.items() if a>=lower-EPS),
                 key=lambda k:(rank[k[0]],str(k)))
    return choice, options, prices
