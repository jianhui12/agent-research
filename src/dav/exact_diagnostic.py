"""Same-observable-state comparison of MC and exact AMCR.

By default follow MC decisions to reproduce a historical failure, auditing
each decision with an exact reference without letting it change execution.
Use --drive exact to follow the exact policy instead.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from time import perf_counter

from .cost_estimator import MonteCarloCostEstimator
from .exact_cost_estimator import ExactCostEstimator
from .policy import AMCRPolicy
from .scenarios import PROFILES, SCENARIO_TOPOLOGIES, make_scenario
from .simulator import SyntheticSimulator


class AuditPolicy:
    def __init__(self, config, *, planner_seed, rollouts, posterior_samples, drive):
        self.mc = AMCRPolicy(MonteCarloCostEstimator(
            config, seed=planner_seed, rollouts=rollouts,
            posterior_samples=posterior_samples))
        self.exact = AMCRPolicy(ExactCostEstimator(config))
        self.drive = drive
        self.index = 0

    def decide(self, state):
        start = perf_counter()
        mc = self.mc.decide(state)
        mc_seconds = perf_counter() - start
        start = perf_counter()
        exact = self.exact.decide(state)
        exact_seconds = perf_counter() - start
        print(f"\nSTATE {self.index} budgets={state.checkpoint()} "
              f"evidence={state.observations}")
        print(f"MC={mc.version_id or 'STOP'} ({mc.reason}, {mc_seconds:.4f}s); "
              f"EXACT={exact.version_id or 'STOP'} ({exact.reason}, {exact_seconds:.4f}s)")
        print(f"{'version':14} {'MC gain':>12} {'MC SE':>10} {'exact gain':>12} "
              f"{'MC score':>12} {'exact score':>12} {'error':>12}")
        exact_map = {a.version_id: a for a in exact.ranking}
        for a in mc.ranking:
            e = exact_map[a.version_id]
            g = a.estimate.marginal_reduction
            eg = e.estimate.marginal_reduction
            print(f"{a.version_id:14} {g:12.6f} {a.estimate.paired_gain_standard_error:10.6f} "
                  f"{eg:12.6f} {a.score:12.6f} {e.score:12.6f} {g-eg:12.6f}")
        if exact.comparison is not None:
            print("Exact recovery paths:", exact.comparison.recovery_paths)
        self.index += 1
        return mc if self.drive == "mc" else exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="derived")
    parser.add_argument("--topology", choices=SCENARIO_TOPOLOGIES, default="multi_output")
    parser.add_argument("--verification-budget", type=float, default=5)
    parser.add_argument("--recovery-budget", type=float, default=10)
    parser.add_argument("--environment-seed", type=int, required=True)
    parser.add_argument("--planner-seed", type=int, required=True)
    parser.add_argument("--graph-seed", type=int, default=0)
    parser.add_argument("--rollouts", type=int, default=64)
    parser.add_argument("--posterior-samples", type=int, default=5000)
    parser.add_argument("--drive", choices=("mc", "exact"), default="mc")
    args = parser.parse_args()
    scenario = replace(PROFILES[args.profile],
                       verification_budget=args.verification_budget,
                       recovery_budget=args.recovery_budget)
    state, config = make_scenario(args.topology, scenario, graph_seed=args.graph_seed)
    policy = AuditPolicy(config, planner_seed=args.planner_seed, rollouts=args.rollouts,
                         posterior_samples=args.posterior_samples, drive=args.drive)
    result = SyntheticSimulator(config).run(state, policy, seed=args.environment_seed)
    # Offline truth is printed only AFTER the policy has finished.
    print("\nREALIZED TRACE:")
    for step in result.steps:
        print(step.index, step.decision.version_id, step.observation,
              step.budget_after)
        if step.recovery is not None:
            print(step.recovery.events)
    print("INITIAL TRUTH:", result.initial_truth)
    print("FINAL TRUTH:", result.final_truth)
    print("STOP:", result.stop_reason)
    print("SUCCESS:", result.success)
    print("TOTAL COST:", result.objective.total)


if __name__ == "__main__":
    main()
