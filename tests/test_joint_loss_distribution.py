"""Independent exhaustive reference for the joint distribution, including old evidence."""
from collections import defaultdict
from itertools import product

import pytest

from dav.exact_belief import ExactBelief, ExactLimitExceeded
from dav.joint_actions import recover_successors
from dav.joint_loss_distribution import joint_loss_distribution
from dav.joint_sampler import PosteriorSamplingError
from dav.models import NodeStatus
from dav.objective import ObjectiveConfig, TaskTarget
from dav.scenarios import ScenarioConfig, make_scenario


def diamond(**kwargs):
    return make_scenario("diamond", ScenarioConfig(
        recovery_semantics="transactional", recovery_mode="derived",
        verification_budget=4, recovery_budget=10, repair_success=1, recompute_success=1, **kwargs))


def test_joint_matches_enumeration_with_shared_parent_and_historical_evidence():
    state, _ = diamond(intrinsic_error=.2, propagation=.6, sensitivity=.8, specificity=.9)
    state.record_verification("D3@v1", "fail")
    _, after, _, _ = next(recover_successors(state, "D1@v1"))
    after.record_verification("D1@v2", "pass")
    cfg = ObjectiveConfig((TaskTarget("D2", 3, 7), TaskTarget("D3", 5, 11)))
    expected = defaultdict(float)

    def prob(error, *parents):
        correct = .8 * (.4 ** sum(parents))
        return 1-correct if error else correct

    # D0 and D2 are one shared draw each, D1 and D3 have two versions.
    for a, b, c, d, e, f in product((0, 1), repeat=6):
        w = (prob(a)*prob(b, a)*prob(c, a)*prob(d, b, c)*prob(e, a)*prob(f, e, c)
             * (.8 if d else .1)*(.2 if e else .9))
        expected[3*c+5*d, 3*c+5*f] += w
    dist = joint_loss_distribution(state, after, cfg)
    assert {(p.old, p.new): p.probability for p in dist.pairs} == pytest.approx(
        {key: value/sum(expected.values()) for key, value in expected.items()})
    assert dist.expected_new-dist.expected_old == pytest.approx(
        dist.expected_degradation-dist.expected_improvement)


def test_deterministic_shared_cause_cannot_degrade():
    state, cfg = diamond(intrinsic_error=0, propagation=1)
    state.graph.versions["D0@v1"].intrinsic_error_prob = .5
    _, after, _, _ = next(recover_successors(state, "D1@v1"))
    dist = joint_loss_distribution(state, after, cfg)
    assert dist.expected_old == pytest.approx(10)
    assert dist.p_harm == dist.p_improve == 0
    assert len(dist.pairs) == 2


def test_joint_axes_empty_duplicate_and_limit():
    state, _ = diamond()
    b = ExactBelief(state.graph, {})
    assert b.joint_probabilities([])[1] == pytest.approx(1.)
    axes, probs = b.joint_probabilities(["D2@v1", "D1@v1", "D2@v1"])
    assert axes == ("D1@v1", "D2@v1")
    assert probs[1].sum() == pytest.approx(b.marginal("D1@v1"))
    with pytest.raises(ExactLimitExceeded):
        ExactBelief(state.graph, {}, max_factor_variables=1).joint_probabilities(axes)
    with pytest.raises(KeyError):
        b.joint_probabilities(["missing"])


def test_blocked_target_has_no_error_charge():
    state, cfg = diamond()
    state.graph.versions["D3@v1"].status = NodeStatus.BLOCKED
    dist = joint_loss_distribution(state, state, cfg)
    assert dist.expected_old == dist.expected_new == 30
    assert dist.p_harm == 0


def test_impossible_and_lost_evidence():
    state, cfg = diamond(intrinsic_error=0, specificity=1)
    after = state.fork()
    state.record_verification("D0@v1", "fail")
    with pytest.raises(PosteriorSamplingError):
        joint_loss_distribution(state, state, cfg)
    with pytest.raises(ValueError, match="evidence"):
        joint_loss_distribution(state, after, cfg)
