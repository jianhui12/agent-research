"""Isolate immutable recovery structure from changing verification evidence."""
from collections import defaultdict
from copy import deepcopy
from math import fsum

import numpy as np

from .certificate_budget import BudgetPlanner
from .error_model import _prob
from .exact_belief import ExactBelief
from .interruptible import PartialMenu
from .joint_loss_distribution import JointLossDistribution, LossPair
from .objective import _partition
from .recovery_risk import _conditional_risk, _mix_risk
from .state import DAVState


def evidence_view(state, v, belief):
    """First positive minimum, pass first on ties. For inference only."""
    a = state.graph.versions[v]
    pc, pe = belief.binary_probabilities(v)
    sen = _prob(a.verifier_sensitivity, "sensitivity")
    spe = _prob(a.verifier_specificity, "specificity")
    values = ((pc*spe + pe*(1-sen), "pass"), (pe*sen + pc*(1-spe), "fail"))
    prob, label = min((t for t in values if t[0]>0),key=lambda t:t[0])
    return prob, label, {**state.observations, v:label}


class Layout:
    """One counterfactual graph per source. No posterior or evidence reuse."""

    def __init__(self, before, template, config):
        after = template.candidate if template.candidate is not None else before
        self.graph = after.graph
        self.cpts = {}
        self.parts = (_partition(before, config), _partition(after, config))
        self.versions = tuple(v for usable,_ in self.parts for _,v in usable)
        self.groups = None

    def _groups(self, axes, shape):
        location = {v:i for i,v in enumerate(axes)}
        def loss(part, bits):
            usable, blocked = part
            return fsum([t.blocked_loss for t in blocked] +
                        [t.error_loss for t,v in usable if bits[location[v]]])
        groups = defaultdict(list)
        for i,bits in enumerate(np.ndindex(shape)):
            groups[loss(self.parts[0],bits),loss(self.parts[1],bits)].append(i)
        return tuple(sorted(groups.items()))

    def condition(self, observations, limit):
        b = ExactBelief(self.graph, observations, max_factor_variables=limit)
        b._cpts = self.cpts
        axes, mass = b.joint_probabilities(self.versions)
        if self.groups is None:
            self.groups = self._groups(axes,mass.shape)
        flat = mass.ravel()
        pairs = []
        for (old,new), indices in self.groups:
            p = fsum(float(flat[i]) for i in indices)
            if p:
                pairs.append(LossPair(old,new,p))
        return JointLossDistribution(tuple(pairs))


class PricedMenu(PartialMenu):
    def __init__(self, probe, engine):
        super().__init__(probe)
        self.engine = engine

    def _price(self, state, belief, template, config, limit):
        if self.engine.variant == "index":
            return super()._price(state,belief,template,config,limit)
        if self.branch is None:
            self.branch = evidence_view(state,self.p.version,belief)
        p,label,obs = self.branch
        if self.engine.variant == "view":
            child = DAVState(state.graph,state.budgets,observations=obs,
                             recovery_semantics="transactional")
            risk = _conditional_risk(child, template, config, limit)
        else:
            layouts = self.engine.layouts
            k = template.version_id
            if k not in layouts:
                layouts[k] = Layout(state,template,config)
            dist = layouts[k].condition(obs,limit)
            risk = _mix_risk(template,config,dist)
        return p,label,risk


def _physical(state):
    """Ordered, value-sensitive snapshot for this synthetic simulator."""
    g = state.graph
    return (tuple(g.logical_nodes.items()),tuple(g.versions.items()),tuple(g.executions.items()),
            tuple(g.graph.nodes(data=True)),tuple(g.graph.edges(data=True)),g.graph.graph,
            state.recovery_semantics,state.budgets.recovery_remaining,state.recovery_results)


class StructuralReuse:
    """A policy is private to one episode. Reuse only over pure verification."""

    def decide(self, state):
        self.hits = 0
        if self.variant in ("index","view"):
            self.templates = {}
            self.layouts = {}
            return super().decide(state)
        obs = state.observations
        previous = getattr(self,"expected_probe",None)
        unchanged = (previous in obs and len(obs)==len(self.previous_obs)+1
                     and self.previous_obs.items() <= obs.items()
                     and self.snapshot == _physical(state)) if previous is not None else False
        if not unchanged:
            self.templates = {}
            self.layouts = {}
            self.snapshot = deepcopy(_physical(state))
        self.expected_probe = None
        decision = super().decide(state)
        if decision.action_kind=="verify":
            self.expected_probe = decision.version_id
            self.previous_obs = obs
        self.last["template_hits"] = self.hits
        return decision

    def _template(self, state, u):
        if self.variant in ("index","view"):
            return super()._template(state,u)
        if u in self.templates:
            self.hits += 1
        else:
            self.templates[u] = super()._template(state,u)
        return self.templates[u]


class CachedJoint(StructuralReuse, BudgetPlanner):
    """A v0.9.17 control with physical templates only."""
    variant = "jcache"
