"""Budget-aware probabilistic recovery on a versioned provenance DAG.

V1: one repair and at most one recomputation attempt per affected artifact;
outcomes are oracle-observed in the simulator. Successful execution yields
UNVERIFIED (not VERIFIED) versions. Callbacks must be replayable/idempotent.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from copy import deepcopy
import math
import random
from typing import Any, Callable

import networkx as nx

from .budget_manager import BudgetManager
from .graph import DependencyGraph
from .models import ArtifactVersion, NodeStatus


RepairFunction = Callable[[ArtifactVersion], Any]
RecomputeFunction = Callable[[str, tuple[ArtifactVersion, ...]], Any]
UNUSABLE = {NodeStatus.INVALID, NodeStatus.STALE, NodeStatus.BLOCKED, NodeStatus.REPAIRING}
RECOVERY_SEMANTICS = ("destructive", "transactional")


@dataclass(frozen=True)
class RecoveryEvent:
    action: str
    version_id: str
    outcome: str
    cost: float
    new_version_id: str | None = None
    reason: str = ""


@dataclass
class RecoveryOutcome:
    source_version_id: str
    repaired_version_id: str | None = None
    replacements: dict[str, str] = field(default_factory=dict)
    affected: set[str] = field(default_factory=set)
    blocked: set[str] = field(default_factory=set)
    events: list[RecoveryEvent] = field(default_factory=list)
    recovery_spent: float = 0.0
    # On rollback, replacements is empty: discarded candidates are not graph
    # versions or evidence, and their provisional IDs are local to this attempt.
    transaction_status: str = "not_transactional"
    discarded_replacements: dict[str, str] = field(default_factory=dict)
    discarded_blocked: set[str] = field(default_factory=set)

    @property
    def success(self) -> bool:
        return self.repaired_version_id is not None and not self.blocked


class RecoveryEngine:
    """Run an observable recovery episode under a hard recovery budget."""

    def __init__(
        self, graph: DependencyGraph, budgets: BudgetManager,
        *, rng: random.Random | None = None,
        success_uniform: Callable[[str, str], float] | None = None,
        recovery_semantics: str = "destructive",
    ) -> None:
        if recovery_semantics not in RECOVERY_SEMANTICS:
            raise ValueError("Unknown recovery semantics")
        self.recovery_semantics = recovery_semantics
        self.graph = graph
        self.budgets = budgets
        self.rng = rng if rng is not None else random.Random()
        self._sequence = 0
        self.success_uniform = success_uniform

    def recover(
        self, source_version_id: str, repair: RepairFunction,
        recompute: RecomputeFunction,
    ) -> RecoveryOutcome:
        if self.recovery_semantics == "transactional":
            return self._recover_transaction(source_version_id, repair, recompute)
        return self._recover_destructive(source_version_id, repair, recompute)

    def _recover_transaction(self, source_version_id, repair, recompute):
        """Stage the *same* recovery macro on a private graph, not a live DAG.

        Commit only when every intended operation completed. Otherwise discard
        the staged graph. The actual budget ledger and observable operation
        results are never rolled back. Values/callbacks must be deepcopy-safe
        and free of irreversible external side effects.
        """
        staged = deepcopy(self.graph)
        engine = RecoveryEngine(staged, self.budgets, rng=self.rng,
                                success_uniform=self.success_uniform)
        engine._sequence = self._sequence
        outcome = engine._recover_destructive(source_version_id, repair, recompute)
        # The legacy engine tracks blocked descendants separately; a failed
        # source can have no descendants. Check successful source AND all scope.
        if (outcome.success
                and set(outcome.replacements) == outcome.affected | {source_version_id}
                and all(event.outcome == "succeeded" for event in outcome.events)):
            # Keep the public graph object identity; replace its owned contents
            # only after the candidate DAG has passed the lineage check.
            staged.validate_graph()
            self.graph.__dict__.update(staged.__dict__)
            self._sequence = engine._sequence
            outcome.transaction_status = "committed"
            return outcome
        outcome.transaction_status = "rolled_back"
        outcome.discarded_replacements = dict(outcome.replacements)
        outcome.discarded_blocked = {
            v for v in outcome.affected | {source_version_id}
            if staged.versions[v].status == NodeStatus.BLOCKED
        }
        outcome.replacements.clear()
        outcome.blocked.clear()
        outcome.repaired_version_id = None
        # No event may claim a committed version that does not exist. Keep
        # operational success/failure labels and costs, plus provisional IDs
        # in discarded_replacements for the offline audit.
        outcome.events = [replace(event, new_version_id=None) for event in outcome.events]
        return outcome

    def _recover_destructive(
        self, source_version_id: str, repair: RepairFunction,
        recompute: RecomputeFunction,
    ) -> RecoveryOutcome:
        graph = self.graph
        source = graph.versions[source_version_id]
        if graph.get_current_version(source.node_id).version_id != source_version_id:
            raise ValueError("Can only repair the current version")
        if source.status in UNUSABLE:
            raise ValueError("Cannot repair an unusable version")
        # Opt-in scenario: derived artifacts must replay their actual inputs.
        # Existing artifacts without the flag retain fresh acquisition semantics.
        parents = tuple(graph.graph.predecessors(source_version_id))
        replay = source.metadata.get("repair_mode") == "replay" and bool(parents)
        action = "recompute" if replay else "repair"
        cost = source.recompute_cost if replay else source.repair_cost
        probability = source.recompute_success_prob if replay else source.repair_success_prob
        self._prob(probability)
        if replay and any(
            graph.versions[p].status in UNUSABLE or
            graph.get_current_version(graph.versions[p].node_id).version_id != p
            for p in parents
        ):
            raise ValueError("Derived recovery requires usable current inputs")
        # Rebuild current descendants only: never reactivate historical outputs.
        affected = {v for v in graph.get_affected_nodes(source_version_id)
                    if graph.get_current_version(graph.versions[v].node_id).version_id == v}
        # Validate configured probabilities/costs before changing the graph.
        self._new_version_parameters(source, repairing=not replay)
        self._cost(cost)
        for v in affected:
            self._prob(graph.versions[v].recompute_success_prob)
            self._cost(graph.versions[v].recompute_cost)
            self._new_version_parameters(graph.versions[v], repairing=False)
        result = RecoveryOutcome(source_version_id, affected=affected)
        initial = self.budgets.recovery_remaining

        if cost > self.budgets.recovery_remaining:
            source.status = NodeStatus.BLOCKED
            self._block(result, affected)
            self._event(result, action, source_version_id, "budget_exhausted", 0)
            return result

        self.budgets.spend_recovery(cost)
        source.status = NodeStatus.REPAIRING
        try:
            value = (recompute(source.node_id, tuple(graph.versions[p] for p in parents))
                     if replay else repair(source))
            repaired = self._uniform(action, source_version_id) < probability
        except Exception as exc:
            repaired = False
            reason = type(exc).__name__
        else:
            reason = ""

        if not repaired:
            source.status = NodeStatus.BLOCKED
            self._block(result, affected)
            self._event(result, action, source_version_id, "failed",
                        cost, reason=reason)
            result.recovery_spent = initial - self.budgets.recovery_remaining
            return result

        new = graph.add_version(source.node_id, value=value,
                                status=NodeStatus.UNVERIFIED, make_current=False,
                                **self._new_version_parameters(source, repairing=not replay))
        edge_metadata = {
            (p, new.version_id): {
                "propagation_prob": graph.graph.edges[p, source_version_id].get("propagation_prob", 1.0),
                "input_role": graph.graph.edges[p, source_version_id].get("input_role"),
            } for p in parents
        } if replay else {}
        graph.record_execution(
            self._execution_id(), action, parents if replay else [], [new.version_id],
            execution_cost=cost,
            metadata={("recomputed_from_version" if replay else "repaired_from_version"): source_version_id},
            edge_metadata=edge_metadata,
        )
        graph.supersede_version(source_version_id, new.version_id)
        result.repaired_version_id = new.version_id
        result.replacements[source_version_id] = new.version_id
        self._event(result, action, source_version_id, "succeeded",
                    cost, new_version_id=new.version_id)

        # Exact old-version lineage; shared descendants are processed once.
        for old_id in nx.lexicographical_topological_sort(graph.graph.subgraph(affected)):
            old = graph.versions[old_id]
            parents = tuple(graph.graph.predecessors(old_id))
            inputs = tuple(result.replacements.get(p, p) for p in parents)
            valid = all(
                graph.versions[p].status not in UNUSABLE
                and graph.get_current_version(graph.versions[p].node_id).version_id == p
                for p in inputs
            )
            if not valid:
                old.status = NodeStatus.BLOCKED
                result.blocked.add(old_id)
                self._event(result, "recompute", old_id, "blocked_input", 0)
                continue

            self._prob(old.recompute_success_prob)
            if old.recompute_cost > self.budgets.recovery_remaining:
                old.status = NodeStatus.BLOCKED
                result.blocked.add(old_id)
                self._event(result, "recompute", old_id, "budget_exhausted", 0)
                continue

            self.budgets.spend_recovery(old.recompute_cost)
            try:
                value = recompute(old.node_id, tuple(graph.versions[p] for p in inputs))
                succeeded = self._uniform("recompute", old_id) < old.recompute_success_prob
            except Exception as exc:
                succeeded = False
                reason = type(exc).__name__
            else:
                reason = ""
            if not succeeded:
                old.status = NodeStatus.BLOCKED
                result.blocked.add(old_id)
                self._event(result, "recompute", old_id, "failed",
                            old.recompute_cost, reason=reason)
                continue

            new = graph.add_version(old.node_id, value=value,
                                    status=NodeStatus.UNVERIFIED, make_current=False,
                                    **self._new_version_parameters(old, repairing=False))
            metadata = {
                (new_parent, new.version_id): {
                    "propagation_prob": graph.graph.edges[original, old_id].get(
                        "propagation_prob", 1.0),
                    "input_role": graph.graph.edges[original, old_id].get("input_role"),
                }
                for original, new_parent in zip(parents, inputs)
            }
            graph.record_execution(
                self._execution_id(), "recompute", inputs, [new.version_id],
                execution_cost=old.recompute_cost,
                metadata={"recomputed_from_version": old_id},
                edge_metadata=metadata,
            )
            graph.supersede_version(old_id, new.version_id)
            result.replacements[old_id] = new.version_id
            self._event(result, "recompute", old_id, "succeeded",
                        old.recompute_cost, new_version_id=new.version_id)

        result.recovery_spent = initial - self.budgets.recovery_remaining
        return result

    @staticmethod
    def _prob(value: float) -> None:
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Probability must be finite and in [0, 1]")

    @staticmethod
    def _cost(value: float) -> None:
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Recovery cost must be finite and non-negative")

    @classmethod
    def _new_version_parameters(cls, old: ArtifactVersion, *, repairing: bool) -> dict[str, Any]:
        """Copy model configuration, never old verification evidence or posterior."""
        intrinsic = (old.repair_residual_error_prob if repairing else
                     old.recompute_intrinsic_error_prob)
        if intrinsic is None and not repairing:
            intrinsic = old.intrinsic_error_prob
        for p in (intrinsic, old.repair_residual_error_prob, old.intrinsic_error_prob,
                  old.verifier_sensitivity, old.verifier_specificity,
                  old.repair_success_prob, old.recompute_success_prob):
            cls._prob(p)
        if old.recompute_intrinsic_error_prob is not None:
            cls._prob(old.recompute_intrinsic_error_prob)
        for cost in (old.verify_cost, old.repair_cost, old.recompute_cost, old.loss_weight):
            cls._cost(cost)
        return {
            "intrinsic_error_prob": float(intrinsic),
            # Intrinsic-only initialization; full marginal is obtained from Error Model.
            "posterior_error_prob": float(intrinsic),
            "verifier_sensitivity": old.verifier_sensitivity,
            "verifier_specificity": old.verifier_specificity,
            "repair_success_prob": old.repair_success_prob,
            "recompute_success_prob": old.recompute_success_prob,
            "verify_cost": old.verify_cost,
            "repair_cost": old.repair_cost,
            "recompute_cost": old.recompute_cost,
            "loss_weight": old.loss_weight,
            "repair_residual_error_prob": old.repair_residual_error_prob,
            "recompute_intrinsic_error_prob": old.recompute_intrinsic_error_prob,
            "metadata": deepcopy(old.metadata),
        }

    def _uniform(self, action: str, version_id: str) -> float:
        """Optional event-keyed noise for paired counterfactual rollouts."""
        value = (self.rng.random() if self.success_uniform is None
                 else self.success_uniform(action, version_id))
        if not isinstance(value, (int, float)) or not 0 <= value < 1:
            raise ValueError("Recovery random draw must be in [0, 1)")
        return value

    def _execution_id(self) -> str:
        while True:
            self._sequence += 1
            execution_id = f"recovery-{self._sequence}"
            if execution_id not in self.graph.executions:
                return execution_id

    @staticmethod
    def _event(
        outcome: RecoveryOutcome, action: str, version: str, status: str,
        cost: float, *, new_version_id: str | None = None, reason: str = "",
    ) -> None:
        outcome.events.append(
            RecoveryEvent(action, version, status, cost, new_version_id, reason)
        )

    def _block(self, outcome: RecoveryOutcome, affected: set[str]) -> None:
        for version_id in affected:
            self.graph.versions[version_id].status = NodeStatus.BLOCKED
            outcome.blocked.add(version_id)
