"""Exact log-space variable elimination for the existing binary noisy-OR DAG.

Operational status is NOT evidence. Historical versions remain in the model;
only ancestors of queried variables and observed versions are needed.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from .error_model import _prob
from .joint_sampler import PosteriorSamplingError


_on_elimination = ContextVar("dav_on_elimination", default=None)


@contextmanager
def count_eliminations(charge):
    """Account only uncached inference calls in the current decision context."""
    token = _on_elimination.set(charge)
    try:
        yield
    finally:
        _on_elimination.reset(token)


class ExactLimitExceeded(RuntimeError):
    """Explicit computational limit; never silently fall back to Monte Carlo."""


@dataclass(frozen=True)
class _Factor:
    scope: tuple[str, ...]
    values: np.ndarray  # log probability, axes in lexicographic scope order


def _guard(scope, max_factor_variables):
    if len(scope) > max_factor_variables:
        raise ExactLimitExceeded(
            f"Exact inference requires a factor with {len(scope)} variables "
            f"(limit {max_factor_variables})")


def _multiply(factors, limit):
    scope = tuple(sorted({v for f in factors for v in f.scope}))
    _guard(scope, limit)
    values = np.zeros((2,) * len(scope), dtype=float)
    for f in factors:
        values += f.values.reshape(tuple(2 if v in f.scope else 1 for v in scope))
    return _Factor(scope, values)


def _cpt(graph, v, limit):
    parents = tuple(sorted(graph.graph.predecessors(v)))
    scope = tuple(sorted((*parents, v)))
    _guard(scope, limit)
    intrinsic = _prob(graph.versions[v].intrinsic_error_prob, f"{v}.intrinsic_error_prob")
    p = np.full((2,) * len(scope), intrinsic, dtype=float)
    for u in parents:
        transmission = _prob(graph.graph.edges[u, v]["propagation_prob"], f"{u}->{v}")
        active = np.arange(2).reshape(tuple(2 if x == u else 1 for x in scope))
        p += (1 - p) * transmission * active
    child = np.arange(2).reshape(tuple(2 if x == v else 1 for x in scope))
    probabilities = np.where(child, p, 1 - p)
    with np.errstate(divide="ignore"):
        return _Factor(scope, np.log(probabilities))


def _likelihood(graph, v, label):
    a = graph.versions[v]
    sen = _prob(a.verifier_sensitivity, f"{v}.sensitivity")
    spe = _prob(a.verifier_specificity, f"{v}.specificity")
    if label == "fail":
        probabilities = [1 - spe, sen]
    elif label == "pass":
        probabilities = [spe, 1 - sen]
    else:
        raise ValueError(f"Invalid observation: {label}")
    with np.errstate(divide="ignore"):
        return _Factor((v,), np.log(probabilities))


class ExactBelief:
    """Read-only inference over a fixed observable state.

    For each marginal, eliminate irrelevant variables analytically and use
    smallest induced factor scope as a deterministic elimination heuristic.
    The returned distribution is exact under the model, up to floating point.
    Do not mutate the supplied graph while this object is in use.
    """
    def __init__(self, graph, observations, *, max_factor_variables=18):
        if type(max_factor_variables) is not int or max_factor_variables < 1:
            raise ValueError("max_factor_variables must be a positive integer")
        self.graph = graph
        self.observations = dict(observations)
        self.limit = max_factor_variables
        self._cpts = {}
        self._evidence = {}
        self._cache = {}
        for v, label in self.observations.items():
            if v not in graph.versions:
                raise KeyError(v)
            self._evidence[v] = _likelihood(graph, v, label)

    def _eliminate(self, query):
        return self._eliminate_except(set() if query is None else {query})

    def _eliminate_except(self, keep):
        charge = _on_elimination.get()
        if charge is not None:
            charge()
        for version in keep:
            if version not in self.graph.versions:
                raise KeyError(version)
        _guard(keep, self.limit)
        relevant = set(self.observations) | keep
        pending = list(relevant)
        while pending:
            for parent in self.graph.graph.predecessors(pending.pop()):
                if parent not in relevant:
                    relevant.add(parent)
                    pending.append(parent)
        factors = []
        for v in sorted(relevant):
            if v not in self._cpts:
                self._cpts[v] = _cpt(self.graph, v, self.limit)
            factors.append(self._cpts[v])
        factors.extend(self._evidence.values())
        remaining = relevant - keep
        while remaining:
            def key(v):
                return (len({u for f in factors if v in f.scope for u in f.scope}), v)
            v = min(remaining, key=key)
            related = [f for f in factors if v in f.scope]
            factors = [f for f in factors if v not in f.scope]
            combined = _multiply(related, self.limit)
            axis = combined.scope.index(v)
            factors.append(_Factor(tuple(u for u in combined.scope if u != v),
                                   np.logaddexp.reduce(combined.values, axis=axis)))
            remaining.remove(v)
        result = _multiply(factors, self.limit)
        log_mass = float(np.logaddexp.reduce(result.values.ravel()))
        if not math.isfinite(log_mass):
            raise PosteriorSamplingError("Evidence has zero probability under the model")
        return result, min(0., log_mass)

    @property
    def log_evidence_probability(self):
        if None not in self._cache:
            self._cache[None] = self._eliminate(None)
        return self._cache[None][1]

    def binary_probabilities(self, version_id):
        if version_id not in self._cache:
            self._cache[version_id] = self._eliminate(version_id)
        factor, _ = self._cache[version_id]
        # Evaluate both masses directly: 1 - p can lose a rare correct event.
        norm = float(np.logaddexp.reduce(factor.values.ravel()))
        return tuple(min(1., max(0., math.exp(float(x) - norm)))
                     for x in factor.values)

    def marginal(self, version_id):
        return self.binary_probabilities(version_id)[1]

    def marginals(self, version_ids: Iterable[str]):
        return {v: self.marginal(v) for v in dict.fromkeys(version_ids)}

    def joint_probabilities(self, version_ids: Iterable[str]):
        """Return (sorted unique axes, posterior tensor), index 1 means error.

        Repeated IDs represent the same random variable. An empty query
        checks that evidence is possible and returns a scalar unit mass.
        """
        factor, _ = self._eliminate_except(set(version_ids))
        norm = np.logaddexp.reduce(factor.values.ravel())
        return factor.scope, np.exp(factor.values - norm)
