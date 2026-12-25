"""Re-select the second recovery source after a post-commit observation."""
from dataclasses import dataclass

from .joint_actions import recovery_candidates, verify_successors
from .joint_recheck import RecheckEvidence, RecheckPlanner
from .policy import feasible_candidates
from .recovery_risk import _operation_template
from .risk_joint_planner import _order


@dataclass(frozen=True)
class SourceEvidence(RecheckEvidence):
    sources: tuple[str, ...]
    blind_source: str | None
    by_label: tuple[tuple[str, str | None], ...]


def shortlist(state, child, direct, plans, mode):
    """Use the existing root ordering only for screening, never for scoring."""
    if mode not in ("pair", "all"):
        raise ValueError("unknown source mode")
    viable = set(recovery_candidates(child))
    def current(v):
        return child.current_version_id(state.graph.versions[v].node_id)
    retry = current(direct.version_id)
    choices = [retry] if retry in viable else []
    if mode == "all":
        return tuple(choices + sorted(viable.difference(choices)))
    ranked = sorted((p for p in plans if p.kind == "recover"), key=_order)
    for p in ranked:
        v = current(p.version_id)
        if v != retry and v in viable:
            choices.append(v)
            break
    return tuple(choices)


class SourcePlanner(RecheckPlanner):
    """Same timing gate and rolling execution as v0.9.7."""
    evidence_class = SourceEvidence

    def __init__(self, config, *, mode="pair", **kwargs):
        if mode not in ("pair", "all"):
            raise ValueError("unknown source mode")
        super().__init__(config, rule="joint", **kwargs)
        self.rule = mode

    def _pool(self, state, child, direct, plans, checks, belief):
        return shortlist(state, child, direct, plans, self.rule), {}

    def _transaction_details(self, state, op):
        return {}

    def _evaluate(self, state, direct, plans):
        op = _operation_template(state, direct.version_id, self.max_recovery_replays)
        self._charge_replays(op.replays)
        child, pc = op.candidate, op.p_commit
        txn = self._transaction_details(state, op)
        empty = (pc, (), None, 0., 0.), dict(sources=(), blind_source=None, by_label=(), **txn)
        if child is None or not pc:
            return empty
        targets = {child.current_version_id(t.logical_node_id) for t in self.config.targets}
        checks = tuple(sorted(v for v in feasible_candidates(child)
                              if v in targets and v not in state.graph.versions))
        belief = self._belief(child.graph, child.observations)
        sources, details = self._pool(state, child, direct, plans, checks, belief)
        if not sources:
            return empty
        cache = {}

        def choose(s, loss):
            # Same source pool for blind, PASS and FAIL. Only physical operation
            # paths are cached. Each loss is conditioned on the actual evidence.
            best, action = loss, None
            for v in sources:
                q = self._terminal_recovery(s, v, cache, loss)
                if q < best - 1e-12:
                    best, action = q, v
            return best, action

        self._visit()
        loss = self._loss(child, belief)
        blind, source = choose(child, loss)
        best, check, labels = blind, None, ()
        for v in checks:
            values, actions = [], []
            for prob, observed, label in verify_successors(child, v, belief):
                self._visit()
                post = self._belief(observed.graph, observed.observations)
                cost, action = choose(observed, self._loss(observed, post))
                values.append((prob, cost))
                actions.append((label, action))
            q = self.config.lambda_v * child.graph.versions[v].verify_cost + self._mean(values)
            if q < best - 1e-12:
                best, check, labels = q, v, tuple(actions)
        if set(cache) != set(sources):
            raise AssertionError("replay trees differ from the screened sources")
        return ((pc, checks, check, pc*(loss-blind), pc*(blind-best)),
                dict(sources=sources, blind_source=source, by_label=labels, **details, **txn))
