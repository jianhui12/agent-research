# DAV v0.4: Exact-H1 and Exact-H2

This branch extends research/dav-exact-estimator-v0.3. The earlier branches
and main are not modified. It keeps the existing version DAG, noisy-OR
belief inference, verification likelihoods, dual budgets, automatic recovery
on FAIL, and realized objective. No verification/recovery decoupling,
rollback, risk penalty, extra verifier, or learned model is introduced.

## Matched policies

| CLI name | Horizon | Ranking | Candidate scope |
| --- | --- | --- | --- |
| amcr_exact | 1 | positive gain / first verification cost | all usable versions |
| exact_h1 | 1 | positive absolute gain | all usable versions |
| exact_h2 | 2 | positive absolute gain | all usable versions |
| terminal_amcr_exact | 1 | positive gain / first verification cost | task targets |
| terminal_exact_h1 | 1 | positive absolute gain | task targets |
| terminal_exact_h2 | 2 | positive absolute gain | task targets |

H1 vs AMCR isolates the ranking objective. H2 vs H1 isolates the horizon
under the same absolute-cost objective. Terminal variants restrict both
planning stages to the same logical target IDs, including new versions.
All six exact policies are opt-in; the 17 default benchmark policies
remain unchanged. Their CSV rollouts column is zero.

## Mathematical definition

Let S include the version graph, observed verifier labels, observed
operational recovery outcomes, and remaining verification/recovery budgets.
Let L(S) be conditional expected terminal loss (error plus noncompletion).
Let F(S) be the feasible verification candidates, and let
c(S,a,S') = lambda_v * spent_v + lambda_r * spent_r be transition costs.
An action still consists of one verification and forced recovery on FAIL.

V_0(S) = L(S)

Q_h(S,a) = sum_{S'} P(S' | S,a) [c(S,a,S') + V_{h-1}(S')]

V_h(S) = min(L(S), min_{a in F(S)} Q_h(S,a))

Each stage can STOP. H1 computes Q_1 with the existing exact estimator.
H2 enumerates all feasible first actions and all positive-mass observable
successors (PASS or FAIL with each reachable recovery outcome). Within
each successor it calculates exact H1 for all feasible second actions,
chooses the smallest expected total or STOP, and averages across successors.
It does not choose the continuation using latent truth or average marginal
outcomes before selecting the second action.

No positive-H1 filter or top-k screening is applied at the first stage.
An information-gathering action with negative immediate gain may have
positive two-step gain. The same posterior evidence and updated version
lineage are used for the second step. Newly created versions can be checked,
but already observed, unusable, or unaffordable versions cannot.

Immediate costs are charged once relative to the root checkpoint; child
estimates use the child checkpoint. The final expected error and blocking
losses are not summed across stages. Ties use the existing deterministic
version-ID ordering; STOP wins at zero gain, including the existing
floating-point zero-gain tolerance.

Only the first action of the plan is executed, then the horizon is replanned
from the actual observation. H2 is receding horizon, not a two-check limit
per episode or a globally optimal policy. Q_2 <= Q_1 for a fixed state and
first action up to numerical tolerance because STOP is an available
continuation. This does not guarantee a lower realized episode cost.

## Important model consistency fix

ScenarioNoise.recovery_uniform uses a persistent key (operation, old version
ID), not a fresh random draw per retry. A failed recomputation can be
attempted again after an upstream repair, e.g. on a still-current blocked
version. The second attempt has the same draw in the original simulator.

v0.4 retains observed operational outcomes in DAVState and conditions the
exact enumerator and hypothetical MC transitions on them. Only operations
actually attempted (success or failure) reveal their outcome. A budget or
input-blocked skip does not. This preserves the event-keyed simulator's
actual trajectories for a fixed action sequence and prevents H2 from
incorrectly resampling previously observed failed operations. It also
corrects H1/AMCR estimates in affected states. The optimistic-recovery
ablation explicitly drops these observations in its hypothetical model.

Consequently, rerun amcr_exact and terminal_amcr_exact on v0.4 for matched
comparisons rather than copying the v0.3 aggregate values. Earlier branches
are retained for reproduction. The independence assumption for previously
unobserved keys and for latent error factors remains the same. This is a
model-consistency correction, not a claim that all real tools fail
persistently on retries.

## Modules and diagnostic fields

- exact_cost_estimator.py exposes successors() shared by H1 and H2.
- exact_lookahead.py provides ExactTwoStepEstimator and ExactHorizonPolicy.
- exact_horizon_diagnostic.py compares exact H1/H2 at identical observable
  states, while executing only the specified policy.
- state.py / transition.py track observable recovery outcomes.
- experiment_policies.py registers new opt-in names.
- tests/test_exact_lookahead.py contains analytical and integration tests.

The H2 comparison extends existing exact fields with horizon, per-action
one_step_expected_total, continuation_probability, successor_count,
second_stage_recovery_replays, and continuations. Each continuation records
probability, label, observed recovery events, remaining budgets, second action
(or null for STOP), and conditional stop/planned total including first costs.
fail_probability is the first verification's FAIL probability;
probability_any_blocked refers to the final planned state. No raw latent truth
is exposed to either planner. Benchmark traces are offline diagnostic data.

Limits default to 18 variables per factor, 4096 engine replays per recovery
enumeration, and 4096 first-stage successor evaluations per H2 call. These
are separate computational caps, not environment budgets. H2 can be much
slower than H1. Exceeding a cap raises ExactLimitExceeded; no silent sampling
or pruning fallback is used. Very large factors, many recovery paths, or many
successors are not suitable for unrestricted exact planning.

## Test and experiments

    pytest -v tests/test_exact_lookahead.py
    pytest -q

The existing 155 cases plus 13 new tests are expected to collect 168 cases.
The tests use hand-calculated counterexamples (absolute gain vs budget
allocation, information-only first check), remaining budgets, conditional
retry failures, state isolation, H2 <= H1, and benchmark JSON serialization.
Test results must be confirmed by executing pytest; merely committing is
not a test pass.

Same-state audit on the previously studied Multi-output episode:

    python -m dav.exact_horizon_diagnostic --environment-seed 10901973707343827012 --drive 1
    python -m dav.exact_horizon_diagnostic --environment-seed 10901973707343827012 --drive 2

Smoke test (12 episode-policy rows):

    python -m dav.benchmark --profiles derived --topologies multi_output --policies amcr_exact exact_h1 exact_h2 terminal_amcr_exact terminal_exact_h1 terminal_exact_h2 --verification-budgets 5 --recovery-budgets 10 --episodes 2 --seed 44 --trace --output results/exact_horizon_smoke_seed44.csv

Exploratory matched pilot (240 rows):

    python -m dav.benchmark --profiles derived --topologies fanout multi_output --policies amcr_exact exact_h1 exact_h2 terminal_amcr_exact terminal_exact_h1 terminal_exact_h2 --verification-budgets 5 --recovery-budgets 10 --episodes 20 --seed 44 --trace --output results/exact_horizon_pilot20_seed44.csv

After checking runtime and traces, increase episodes to 100 (1200 rows) with
a distinct output filename. Seed 44 is an exploratory reused seed; select
independent evaluation seeds before making confirmatory claims.

Primary comparisons: H2 vs H1, terminal H2 vs terminal H1, full H2 vs
terminal H2. The AMCR vs H1 comparison checks whether changing the ranking
rule alone accounts for gains. Report paired cost differences, success,
correct output rate, completion, correction/degradation, blocking loss,
recovery attempts and runtime. Compare actual trajectories and same-state
Q1/Q2, not only aggregates. If H2 does not improve performance, it may be
the forced recovery action space, finite horizon, or model/parameter
limitations; do not infer the cause from one sample alone.
