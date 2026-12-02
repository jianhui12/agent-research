"""Same-state exact H1 vs H2 diagnostic for historical synthetic episodes."""
from __future__ import annotations

import argparse
from dataclasses import replace
from time import perf_counter

from .exact_lookahead import ExactHorizonPolicy
from .scenarios import PROFILES, SCENARIO_TOPOLOGIES, make_scenario
from .simulator import SyntheticSimulator


class HorizonAuditPolicy:
    def __init__(self, config, *, drive=2, terminal=False):
        targets = tuple(t.logical_node_id for t in config.targets) if terminal else None
        self.h1 = ExactHorizonPolicy(config, horizon=1, target_ids=targets)
        self.h2 = ExactHorizonPolicy(config, horizon=2, target_ids=targets)
        self.drive = drive
        self.index = 0

    def decide(self, state):
        start = perf_counter()
        h1 = self.h1.decide(state)
        t1 = perf_counter() - start
        start = perf_counter()
        h2 = self.h2.decide(state)
        t2 = perf_counter() - start
        print(f"\nSTATE {self.index} budgets={state.checkpoint()} "
              f"evidence={state.observations}")
        print("Observed operation results:", state.recovery_results)
        print(f"H1={h1.version_id or 'STOP'} ({t1:.4f}s); "
              f"H2={h2.version_id or 'STOP'} ({t2:.4f}s)")
        if h2.comparison is not None:
            c = h2.comparison
            print(f"STOP cost: {c.baseline.expected_total:.6f}")
            print(f"{'version':14} {'Q1':>12} {'Q2':>12} "
                  f"{'Q1-Q2':>12} {'gain H2':>12} {'P(continue)':>12}")
            for a in h2.ranking:
                v = a.version_id
                q1 = h1.comparison.candidates[v].expected_total
                q2 = a.estimate.expected_total
                print(f"{v:14} {q1:12.6f} {q2:12.6f} {q1-q2:12.6f} "
                      f"{a.estimate.marginal_reduction:12.6f} "
                      f"{c.continuation_probability[v]:12.6f}")
            if h2.version_id is not None:
                print("H2 contingent plan for selected first action:")
                for b in c.continuations[h2.version_id]:
                    print(f"  p={b.probability:.6f} {b.observation} "
                          f"events={b.recovery_events} "
                          f"second={b.second_action or 'STOP'} "
                          f"stop={b.stop_cost:.6f} plan={b.planned_cost:.6f}")
        self.index += 1
        return h1 if self.drive == 1 else h2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="derived")
    parser.add_argument("--topology", choices=SCENARIO_TOPOLOGIES, default="multi_output")
    parser.add_argument("--verification-budget", type=float, default=5)
    parser.add_argument("--recovery-budget", type=float, default=10)
    parser.add_argument("--environment-seed", type=int, required=True)
    parser.add_argument("--graph-seed", type=int, default=0)
    parser.add_argument("--drive", type=int, choices=(1, 2), default=2)
    parser.add_argument("--terminal", action="store_true")
    args = parser.parse_args()
    scenario = replace(PROFILES[args.profile],
                       verification_budget=args.verification_budget,
                       recovery_budget=args.recovery_budget)
    state, config = make_scenario(args.topology, scenario, graph_seed=args.graph_seed)
    result = SyntheticSimulator(config).run(
        state, HorizonAuditPolicy(config, drive=args.drive, terminal=args.terminal),
        seed=args.environment_seed)
    print("\nREALIZED TRACE:")
    for step in result.steps:
        print(step.index, step.decision.version_id, step.observation, step.budget_after)
        if step.recovery is not None:
            print(step.recovery.events)
    print("INITIAL TRUTH:", result.initial_truth)
    print("FINAL TRUTH:", result.final_truth)
    print("STOP:", result.stop_reason)
    print("SUCCESS:", result.success)
    print("TOTAL COST:", result.objective.total)


if __name__ == "__main__":
    main()
