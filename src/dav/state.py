"""Observable DAV state and isolated candidate-rollout snapshots.

Ground truth is deliberately not stored in DAVState. Historical evidence is
keyed by immutable artifact version IDs, never by a mutable logical node ID.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Iterable, Mapping

import networkx as nx

from .budget_manager import BudgetManager
from .error_model import RiskEstimate, infer_error_risks
from .graph import DependencyGraph
from .models import NodeStatus
from .recovery_engine import RECOVERY_SEMANTICS


UNUSABLE = {NodeStatus.INVALID, NodeStatus.STALE, NodeStatus.BLOCKED,
            NodeStatus.REPAIRING}


@dataclass(frozen=True)
class BudgetSnapshot:
    verification_remaining: float
    recovery_remaining: float

    def __post_init__(self) -> None:
        for value in (self.verification_remaining, self.recovery_remaining):
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Budget snapshot must contain finite non-negative balances")


@dataclass(frozen=True)
class ActionCosts:
    verification: float
    recovery: float


class DAVState:
    """Observable state; incoming graph and budgets are owned by this state.

    Initial observations are pre-existing evidence, already accounted for
    in the supplied remaining budgets. Record new checks via record_verification.
    A fork preserves the accounting origin but owns independent mutable objects.
    """

    def __init__(self, graph: DependencyGraph, budgets: BudgetManager, *,
                 observations: Mapping[str, str] | None = None,
                 recovery_semantics: str = "destructive") -> None:
        if recovery_semantics not in RECOVERY_SEMANTICS:
            raise ValueError("Unknown recovery semantics")
        self.recovery_semantics = recovery_semantics
        self.graph = graph
        self.budgets = budgets
        self._observations: dict[str, str] = {}
        for version_id, observation in (observations or {}).items():
            if version_id not in graph.versions:
                raise KeyError(f"Unknown observation version: {version_id}")
            self._observations[version_id] = self._normalize(observation)
        # Observed operation outcomes, keyed exactly as ScenarioNoise.
        # Repeated attempts on the same old version reuse the event draw.
        self._recovery_results: dict[tuple[str, str], bool] = {}
        # Only successful transactions create addressable versions. A source
        # can itself be a replay, so action names cannot identify the source.
        self._batches: dict[str, tuple[tuple[str, str], ...]] = {}
        self._origin = self.checkpoint()

    @property
    def observations(self) -> dict[str, str]:
        """Return a copy; evidence cannot be silently overwritten."""
        return dict(self._observations)

    @property
    def recovery_results(self) -> dict[tuple[str, str], bool]:
        """Observed attempted operation results, not latent correctness."""
        return dict(self._recovery_results)

    def record_recovery(self, outcome) -> None:
        """Retain attempted events only; skipped operations reveal no draw."""
        for event in outcome.events:
            if event.outcome not in ("succeeded", "failed"):
                continue
            if event.reason:
                raise RuntimeError("Synthetic operation callback failed unexpectedly")
            key = (event.action, event.version_id)
            success = event.outcome == "succeeded"
            if key in self._recovery_results and self._recovery_results[key] != success:
                raise RuntimeError(f"Inconsistent repeated recovery event: {key}")
            self._recovery_results[key] = success

        if (self.recovery_semantics == "transactional"
                and outcome.transaction_status == "committed"):
            source = outcome.replacements[outcome.source_version_id]
            self._batches[source] = tuple(outcome.replacements.items())

    def committed_batch(self, source):
        """Old -> new for the transaction rooted at this new source version."""
        return dict(self._batches.get(source, ()))

    def recovery_predecessors(self):
        """Immediate predecessor of every version from a recorded commit."""
        return {new: old for batch in self._batches.values() for old, new in batch}

    def recovery_uniform(self, action, version_id, fresh_uniform):
        """Condition a hypothetical draw on an already observed event."""
        key = (action, version_id)
        if key not in self._recovery_results:
            return fresh_uniform(action, version_id)
        return 0.0 if self._recovery_results[key] else math.nextafter(1.0, 0.0)

    def fork(self) -> DAVState:
        """Deep-copy graph (including values/metadata), budgets, and evidence.

        External resources and callbacks are not part of this observable state.
        Artifact payloads must be deepcopy-compatible.
        """
        return deepcopy(self)

    def checkpoint(self) -> BudgetSnapshot:
        return BudgetSnapshot(self.budgets.verification_remaining,
                              self.budgets.recovery_remaining)

    def costs_since(self, checkpoint: BudgetSnapshot | None = None) -> ActionCosts:
        origin = self._origin if checkpoint is None else checkpoint
        now = self.checkpoint()
        verification = origin.verification_remaining - now.verification_remaining
        recovery = origin.recovery_remaining - now.recovery_remaining
        if verification < 0 or recovery < 0:
            raise ValueError("Budget balance increased since accounting checkpoint")
        return ActionCosts(verification, recovery)

    def current_version_id(self, logical_node_id: str) -> str | None:
        return self.graph.logical_nodes[logical_node_id].current_version_id

    def is_usable(self, version_id: str) -> bool:
        """Check operational availability, not correctness or verifier PASS.

        A current output with any stale/noncurrent/blocked ancestor is unavailable.
        """
        if version_id not in self.graph.versions:
            raise KeyError(f"Unknown artifact version: {version_id}")
        lineage = nx.ancestors(self.graph.graph, version_id) | {version_id}
        return all(
            self.graph.versions[v].status not in UNUSABLE
            and self.current_version_id(self.graph.versions[v].node_id) == v
            for v in lineage
        )

    def record_verification(self, version_id: str, observation: str) -> None:
        """Charge exactly once and store one binary observation for this version.

        A FAIL is evidence, not an oracle label. This method does not invalidate
        outputs or imply repair; that is a separate policy action.
        """
        normalized = self._normalize(observation)
        if not self.is_usable(version_id):
            raise ValueError(f"Cannot verify unusable version: {version_id}")
        if version_id in self._observations:
            raise ValueError(f"Version already has verification evidence: {version_id}")
        version = self.graph.versions[version_id]
        for p in (version.verifier_sensitivity, version.verifier_specificity):
            if not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError("Verifier parameters must be finite probabilities")
        self.budgets.spend_verification(version.verify_cost)
        self._observations[version_id] = normalized

    def infer_risks(self, target_version_ids: Iterable[str], *,
                    method: str = "exact", samples: int = 10000,
                    seed: int | None = None, max_exact_events: int = 20) -> RiskEstimate:
        targets = list(dict.fromkeys(target_version_ids))
        for version_id in targets:
            if not self.is_usable(version_id):
                raise ValueError(f"Cannot evaluate unusable target: {version_id}")
        # Evidence on old outputs can still inform unchanged ancestors.
        # New versions do not inherit observations from replaced versions.
        return infer_error_risks(
            self.graph, target_version_ids=targets, observations=self._observations,
            method=method, samples=samples, seed=seed,
            max_exact_events=max_exact_events, include_evidence_history=True,
        )

    @staticmethod
    def _normalize(observation: str) -> str:
        if not isinstance(observation, str) or observation.lower() not in ("pass", "fail"):
            raise ValueError("Verification observation must be 'pass' or 'fail'")
        return observation.lower()
