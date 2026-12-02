# Exact one-step Cost Estimator (reference branch v0.3)

This branch extends the stable expanded benchmark (base research/dav-dual-budget-v0.1).
It does not merge or modify the existing two-step branch or main. The original
AMCR, MonteCarloCostEstimator, RecoveryEngine and simulator remain unchanged.

## Purpose and scope

Separate one-step action-value estimation error from limitations of the greedy
ranking and the forced recover-on-FAIL transition. This is exact under the
current probabilistic model (up to floating point), not a globally optimal
policy, not oracle access to actual error labels, and not a real-agent result.

For a state S with evidence O and current budget checkpoint, let L(S) be
the sum of expected error losses of usable required outputs and deterministic
noncompletion penalties of unavailable outputs. Previously spent costs are sunk.

    Q_stop(S) = L(S)
    Q(S,v) = sum_o P(o | S,v) sum_rho P(rho | S,v,o)
        [L(S_{v,o,rho}) + lambda_v C_v + lambda_r C_r]
    Delta(S,v) = Q_stop(S) - Q(S,v)

On PASS there is one no-recovery outcome. On FAIL the same RecoveryEngine
used by the actual synthetic transition determines affordable attempts,
partial failures, input blocking, version replacements and exact costs.

## Implementation

- exact_belief.py: log-space variable elimination on the binary noisy-OR
  Bayesian network of immutable versions. For a query, retain ancestors of
  the query and of every observed version (including historical evidence).
  Integrate out other variables. Conditional tables are constructed from
  the original intrinsic and edge probabilities. Sum out variables using a
  deterministic smallest-induced-scope heuristic. No independent-marginal
  approximation. Verify likelihoods are unary factors. Status is not
  evidence.
- exact_cost_estimator.py: evaluate STOP, then PASS/FAIL and reachable
  operational recovery outcomes. Recovery prefix replay supplies legal
  deterministic uniform values to the unchanged engine, branches only at
  actually attempted stochastic operations, and assigns each leaf its
  product probability. No exception-driven branching inside the engine.
  For each leaf, evaluate terminal risk on its actual replacement graph
  conditioned on all previous observations and the new verification label.
  Under the current model, operational outcomes are independent of latent
  error labels given the state, action and verification observation;
  new intrinsic errors and transmission events are independent primitives.
  This permits integrating them through Bayesian inference instead of
  sampling or explicitly enumerating every new error assignment.
- exact_diagnostic.py: compare MC and exact estimates at the SAME observable
  state, following either MC or exact actions. Truth is printed only after
  episode completion. It distinguishes value estimation differences from
  different states caused by earlier divergent actions.

The objective is additive across task targets. Exact marginal probabilities
are therefore sufficient for the error-loss expectation; their correlations
are preserved in inference, not discarded by independent marginal sampling.
Probability of any blocked target is exact across operational outcome paths.
This does not compute probability of all outputs being correct or tail risk.

## API and diagnostics

    from dav.exact_cost_estimator import ExactCostEstimator
    from dav.policy import AMCRPolicy

    estimator = ExactCostEstimator(config)
    comparison = estimator.estimate_many(state, candidate_version_ids)
    policy = AMCRPolicy(estimator)

AMCR retains its original gain / verification-cost ranking, positive-gain
stopping, version-ID tie break and hard candidate constraints. Numerical gains
within 1e-12 times the objective magnitude (at least 1) are rounded to zero.
The comparison implements the original ActionEstimate and CostComparison
fields and adds per-candidate recovery_paths and recovery_replays.
rollouts=0, posterior_method=exact_variable_elimination, ESS=None and both
standard errors=0 indicate that no Monte Carlo sampling was used. They do NOT
mean the realized loss is deterministic.

Limits: max_factor_variables=18 (maximum binary factor scope, up to 2^18
entries per factor) and max_recovery_replays=4096 per candidate. ExactLimitExceeded
is raised instead of silently switching to Monte Carlo. Zero-probability
evidence also raises. Limits can be changed in the estimator constructor.
The CLI uses these defaults. Computational cost remains exponential in
induced width and the number of reachable recovery branches. Ancestral
pruning and factor elimination avoid a simple cap on total historical
versions but do not remove this worst case. The estimator assumes the
unchanged synthetic placeholder callbacks, not arbitrary real tools.

## Test and run

    pytest -v tests/test_exact_cost_estimator.py
    pytest -q

18 additional collected cases are expected; if the base has 137 cases, 155
in total. Tests include a hand-calculated single-node Q=5.98 vs STOP=8,
exact posterior agreement with full joint enumeration, a shared ancestor
diamond, historical evidence, partial recovery and recovery exhaustion,
derived input replay, state isolation, impossible evidence/explicit limits,
MC agreement, zero-probability branches and paired benchmark/audit checks.

First reproduce the problematic episode 6 using its existing MC64 decisions:

    python -m dav.exact_diagnostic --environment-seed 10901973707343827012 --planner-seed 14131975287997543761 --rollouts 64 --drive mc

The default graph/profile/budgets are multi_output, derived, V=5, R=10.
Repeat with --drive exact to execute the exact choices. In the first audit,
the exact policy does not affect the actual trajectory. Inspect whether the
exact gain or gain/cost of D3@v1 and D4@v2 is below that of alternatives
or STOP at the very same states, rather than comparing estimates at
different states. Then compare realized outcomes under the same environment
seed. One selected failure case is diagnostic, not an unbiased evaluation.

Smoke test (8 rows):
    
    python -m dav.benchmark --profiles derived --topologies multi_output --policies terminal_amcr amcr terminal_amcr_exact amcr_exact --verification-budgets 5 --recovery-budgets 10 --episodes 2 --rollouts 64 --seed 44 --trace --output results/exact_smoke_seed44.csv

Main paired experiment (400 rows):

    python -m dav.benchmark --profiles derived --topologies fanout multi_output --policies terminal_amcr_exact amcr_exact --verification-budgets 5 --recovery-budgets 10 --episodes 100 --seed 44 --trace --output results/derived_exact_seed44.csv

Compare with the previously generated MC64/256/1024 records using identical
topology, scenario, episode and environment seed. The two exact policies
use the same estimator; only candidate scope differs. Default benchmark
policies still contain the original 17 entries; exact strategies are opt-in
CLI choices. The MC --rollouts and --posterior-samples arguments do not
control exact estimation. Exact episode rows explicitly store rollouts=0;
the manifest records the requested MC setting for the run. Use a fresh
output filename. Retain commit SHA and files. If a computational cap is
hit, report it and do not drop episodes.

## Interpretation

- Exact vs MC on the same state: quantifies estimation differences under
  the model, not differences in observed task outcomes.
- Exact full vs Exact terminal: tests the incremental value of open
  intermediate-node checks with sampling error removed.
- Exact vs MC on paired episodes: tests realized performance consequences,
  not necessarily monotone in estimation precision.
- Exact still uses one-step greedy verification, not independent recovery
  actions or rollback. If it underperforms, investigate planning and
  action-space limitations. A future decoupled action space needs its own
  lookahead; this module does not implement it.
- Seed 44 has been used for exploratory diagnosis. Freeze configurations
  before a later independent evaluation. Report paired intervals, accuracy,
  completion, recovery failures, cost and runtime, rather than choosing the
  lowest observed mean as proof of superiority.
