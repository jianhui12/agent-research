# DAV v0.8: Transaction-aware joint verification and recovery

## Motivation and scope

Seed49 (500 random_dag episodes, derived, Bv=5, Br=10) did not reproduce
the seed48 cost improvement of Joint V2R1. Relative to Exact H1 the joint
policy reduced incorrect outputs (633 -> 596) but increased blocked outputs
(61 -> 87), and mean J was 30.8805 vs 30.7480. Trace analysis implicated
large destructive cascades; operation-success/semantic-correctness remain
separate events.

This release tests **atomic operational rollback** as a new transition model,
not a change to the objective or a claim of proven performance/novelty.
The default remains v0.7 destructive recovery. Both forced-recovery
baselines and independent joint planners use the selected transition.

## Model

Let state contain the versioned provenance DAG G, verification observations O,
observable operation outcomes M, and hard balances Bv, Br. A recovery action
stages exactly the old recovery macro in an isolated graph. The operation
sequence, probabilities, costs and event-keyed noise are unchanged.

* Commit iff the source AND every intended current descendant was successfully
  produced and lineage is valid. Publish all replacements together. Newly
  committed versions stay UNVERIFIED; prior verification evidence remains
  associated with historical versions.
* Roll back on a failed operation, unavailable dependency or exhausted budget.
  The committed graph, all current versions, old latent labels and old
  verification evidence stay unchanged. No new latent variables are created.
* Always retain actually spent recovery budget and observed operation outcomes.
  Skipped operations reveal no stochastic draw. Failed staging never
  produces an available output. In a rolled-back event, new_version_id is
  null; discarded_replacements lists provisional candidate IDs local to this
  attempt (not permanent version IDs). discarded_blocked is the staged
  failure scope, not actual blocked outputs.

The same observed operation key (action, old-version-id) is used as in v0.7.
In particular, a repeat attempt on exactly the same old key after rollback
does NOT receive an independent retry draw. Exact enumeration conditions
on the recorded outcome. This conservative model preserves paired noise
and avoids inconsistent exact vs simulated outcomes; fresh retry semantics
would require a new identified stochastic model.

For a fixed observable state s and operational branches omega of a recovery a,
the exact planning value (at remaining recovery depth 1) is

    Q_tx(s,a) = sum_omega P(omega|s,a) [
        lambda_r C_omega +
        (L(G_omega,O) if commit else L(G,O))
    ].

At depth >1, a rollback successor keeps the new operation evidence and lower
remaining budget, and the full Bellman continuation is evaluated. At depth 1,
the terminal loss on every rollback branch is exactly the original STOP
cost; the joint planners avoid redundant variable elimination for those
branches. Template reuse/memoization remain limited to verification-only
scopes. No posterior correctness labels enter the commit decision, and the
exact estimator and actual simulator call the same engine.

With all initial targets operationally available, atomic rollback preserves
availability by construction. A zero blocked-loss result is therefore a
mechanism property under this synthetic model, not experimental proof of
better semantic correctness or joint decision superiority. It is possible
to commit an incorrect result even if all operations execute successfully.

## Implementation

* recovery_engine.py: opt-in isolated graph staging, commit/rollback, trace
  status and discarded candidates; same hard budget object.
* state.py/scenarios.py: independent recovery_semantics axis (not the
  existing acquire/derived recovery_mode).
* transition.py, joint_actions.py, exact_cost_estimator.py: shared actual
  and hypothetical transitions.
* joint_planner.py, efficient_joint_planner.py: exact rollback terminal-loss
  reuse; exact_lookahead.py and efficient_joint_planner.py: continuation status.
* benchmark.py: complete metrics and trace, factorial scenario registration.
  SQLite group keys/configuration continue to identify each scenario and
  episode. Both modes reuse identical environment/planner/graph seeds;
  the two modes are saved as separate internally paired groups.

No external persistent side effects are rolled back. Artifacts/callbacks must
be compatible with deepcopy and staging. Version/storage overhead and
compensation of external tools are not modeled. All operations the original
macro attempts are still charged; the first version deliberately does not
short-circuit on a failed descendant or preflight full cascade affordability.

## Smoke and proposed factorial experiments

Use a new output/checkpoint after any source change. No old CSV/checkpoint
can be resumed under the new source digest. Existing progress isolation,
parallelism and --resume are unchanged.

    mkdir -p results/logs
    nohup python -u -m dav.benchmark \
      --profiles derived --topologies diamond fanout random_dag \
      --policies terminal_exact_h1 exact_h1 exact_h2 joint_v1r1 joint_v2r1_memo \
      --recovery-semantics destructive transactional \
      --verification-budgets 5 --recovery-budgets 10 \
      --episodes 5 --seed 50 --workers 8 --progress-interval 5 --trace \
      --output results/transactional_smoke5_seed50.csv \
      > results/logs/transactional_smoke5_seed50.log 2>&1 < /dev/null &
    echo $! > results/logs/transactional_smoke5_seed50.pid

Original scenario IDs are preserved for destructive, and transactional IDs
append _txn. The per-row and summary recovery_semantics column is authoritative.
The trace has transaction_status, discarded_replacements and discarded_blocked.
CSV rows count transaction_commits, transaction_rollbacks,
discarded_candidate_versions and rollback_recovery_cost (summary reports their
per-episode means, not totals).

First inspect the mechanism using seed49 and a new development smoke seed.
The main controlled comparison with independent seed(s) should compare
Joint V1R1 to Exact H1 **within transactional semantics**, and compare
their cost effects across the two semantics. Terminal Exact H1 remains a
critical cheap comparator; H2 and V2R1 check planning-depth effects.
Use a matched factorial design, not a comparison of a new joint algorithm
under rollback vs a baseline without rollback. Check that both mode groups
are complete and pair by topology, parameters excluding recovery_semantics,
episode and all three seeds before computing paired uncertainty. Preserve
J/error/blocked/compute/accuracy/success, correction/degradation, tail costs,
transaction commit/rollback and charged rollback costs. Do not tune using
the confirmatory seed.

## Regression cases (fixed original joint action sequence, not replanning)

| Episode (seed49) | Destructive J | Transactional J | Result |
|---|---:|---:|---|
| 69 | 91.75 | 41.75 | rollback, three outputs remain available |
| 141 | 91.50 | 61.50 | rollback, three outputs remain available |
| 121 | 62.25 | 62.25 | commit; semantic errors persist |
| 352 | 3.00 | 3.00 | successful commit, benefit retained |

These regressions isolate transition behavior with identical original
actions and random seeds; do not interpret them as adaptive-policy
benchmark results. The tests reproduce the exact seed and action sequence,
verify both costs, and check that the actually spent budgets are unchanged.
A future semantic-aware commit policy would require additional observable
candidate checks, exact costs and updated evidence handling.

## Implementation validation (local)

* 229 tests passed (211 legacy + 18 new parameterized cases), Python 3.12.16,
  NumPy 2.3.5, NetworkX 3.7.
* Smoke: seed50, diamond/fanout/random_dag, 2 episodes per topology and mode,
  Terminal H1 / Exact H1 / Joint V1R1 / Joint V2R1 Memo, 6 workers:
  48/48 rows and traces, all paired seeds/graphs/initial truths and budget/J
  identities checked. Completed-checkpoint resume rebuilt identical CSV,
  summary and JSONL bytes. Five transactions committed and no rollback was
  encountered in this particular small smoke.
* Stress: seed51, 6 random_dag episodes per mode, Terminal H1 / Exact H1 /
  Joint V1R1, repair_success=.7, recompute_success=.8, 6 workers:
  36/36 rows and traces with matched initial worlds; 25 commits and 4
  rollbacks, charged rollback recovery cost totaling 7.0. All transactional
  outputs remained available. This small stress is a mechanism test only,
  not a statistical evaluation or evidence of a joint-planner advantage.
