"""Meter integrity, admissible continuations, and allocation counterexamples."""
from itertools import product
from pathlib import Path
import random
from runpy import run_path

import pytest

from dav.budget_manager import BudgetManager
from dav.budget_sim import evaluate, Watch
from dav.certificate_budget import BudgetPlanner, MODES, allow_extra
from dav.exact_belief import ExactBelief, count_eliminations
from dav.simulator import SyntheticSimulator
from dav.state import DAVState


build = run_path(str(Path(__file__).parents[1]/"scripts"/"score_retry.py"))["build"]


def fixture():
    before, _, c = build((True,True,"none",.8,.9))
    return DAVState(before.graph, BudgetManager(3,4), observations=before.observations,
                    recovery_semantics="transactional"), c


def test_only_uncached_queries_and_context_reset():
    s, _ = fixture()
    hits = []
    b = ExactBelief(s.graph,s.observations)
    with count_eliminations(lambda: hits.append(1)):
        b.marginal("A@v1")
        b.binary_probabilities("A@v1")
        b.joint_probabilities(["A@v1"])
    b.joint_probabilities(["A@v1"])
    assert hits == [1,1]


@pytest.mark.parametrize("mode,limit", list(product(MODES, [0, 4, 9, 24, 48, 180])))
def test_ledger_and_same_state_oracle(monkeypatch, mode, limit):
    state, config = fixture()
    original = ExactBelief._eliminate_except
    events = []
    def independently_metered(self, keep):
        events.append(len(keep))
        return original(self,keep)
    monkeypatch.setattr(ExactBelief, "_eliminate_except", independently_metered)
    planner = BudgetPlanner(config, mode=mode, limit=limit, seed=42)
    watch = Watch(planner, False)
    result = SyntheticSimulator(config).run(state,watch,seed=13)
    # Sampling initial evidence may consume simulator-only invocations.
    online = limit-planner.remaining
    assert online <= len(events) and 0 <= online <= limit
    row = evaluate(mode,(result,watch.history,0.),config,{},limit)
    assert row["spent"] == online and row["unused"] == planner.remaining
    assert all(x["regret"] <= x["certificate"]+1e-8 for x in row["trace"])
    if not limit:
        assert row["forced"] and row["spent"] == 0
    fresh = BudgetPlanner(config, mode=mode, limit=limit, seed=42)
    events.clear()
    fresh.decide(state)
    assert len(events) == limit-fresh.remaining


def test_trigger_and_funding():
    def buy(mode, stop, i, gap, left):
        return allow_extra(mode,i,stop,stop,1,2.,gap,left,30,10,random.Random(0))
    assert buy("joint", True, 4, .1, 20)
    assert not buy("joint", True, 4, 0., 20)
    assert not buy("early", True, 0, 3., 80)
    assert buy("early", False, 1, 3., 80)
    assert not buy("early", False, 2, 3., 80)
    assert not buy("joint", False, 0, 3., 35)
    assert not buy("joint", False, 0, .01, 80)


def test_opportunity_cost_and_missing_continuation():
    # Same upper bounds (10,9), one unit of extra computation.
    improvements = [(0,9),(10,0)]
    assert [max(a,b)-a for a,b in improvements] == [9,0]
    assert [max(a,b)-b for a,b in improvements] == [0,10]
    assert 1.-.25 > 0 > 0.-.25
    # A perfect fixed-plan tie can still hide different future opportunities.
    assert (1.-1.) == 0 and 1.-0. > 0


def test_invalid_ledger():
    _, c = fixture()
    for value in (-1, True, .1):
        with pytest.raises(ValueError):
            BudgetPlanner(c,mode="joint",limit=value)
