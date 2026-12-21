"""Joint terminal losses under an original and a successor snapshot."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np

from .exact_belief import ExactBelief
from .objective import ObjectiveConfig, _partition
from .state import DAVState


@dataclass(frozen=True)
class LossPair:
    old: float
    new: float
    probability: float


@dataclass(frozen=True)
class JointLossDistribution:
    """Semantic losses only. Operational spending is accounted separately."""
    pairs: tuple[LossPair, ...]

    def __post_init__(self):
        if any(not math.isfinite(x) or x < 0 for p in self.pairs
               for x in (p.old, p.new, p.probability)):
            raise ValueError("Losses and probabilities must be finite and nonnegative")
        if not math.isclose(math.fsum(p.probability for p in self.pairs), 1.,
                            rel_tol=1e-10, abs_tol=1e-10):
            raise ArithmeticError("Invalid joint loss probability mass")

    @property
    def expected_old(self):
        return math.fsum(p.probability * p.old for p in self.pairs)

    @property
    def expected_new(self):
        return math.fsum(p.probability * p.new for p in self.pairs)

    @property
    def p_harm(self):
        return math.fsum(p.probability for p in self.pairs if p.new > p.old)

    @property
    def p_improve(self):
        return math.fsum(p.probability for p in self.pairs if p.new < p.old)

    @property
    def expected_degradation(self):
        return math.fsum(p.probability * max(0., p.new - p.old) for p in self.pairs)

    @property
    def expected_improvement(self):
        return math.fsum(p.probability * max(0., p.old - p.new) for p in self.pairs)


def joint_loss_distribution(before: DAVState, after: DAVState, config: ObjectiveConfig,
                            *, max_factor_variables=18) -> JointLossDistribution:
    """The successor graph retains old versions and all historical evidence.

    Partition each snapshot BEFORE querying the successor graph: superseded
    old targets were usable at decision time. A blocked target has fixed loss.
    """
    if not before.observations.items() <= after.observations.items():
        raise ValueError("Successor lost historical evidence")
    old, new = (_partition(s, config) for s in (before, after))
    belief = ExactBelief(after.graph, after.observations,
                         max_factor_variables=max_factor_variables)
    scope, probs = belief.joint_probabilities(v for targets, _ in (old, new)
                                             for _, v in targets)
    axes = {v: i for i, v in enumerate(scope)}

    def loss(partition, bits):
        usable, blocked = partition
        return math.fsum([t.blocked_loss for t in blocked] +
                         [t.error_loss for t, v in usable if bits[axes[v]]])

    masses = defaultdict(list)
    for bits, probability in np.ndenumerate(probs):
        if probability:
            masses[loss(old, bits), loss(new, bits)].append(float(probability))
    return JointLossDistribution(tuple(LossPair(a, b, math.fsum(ps))
                                       for (a, b), ps in sorted(masses.items())))
