"""Reconsider a proposed single recovery after a failed post-commit check."""
from dataclasses import dataclass, replace
import math

from .policy import feasible_candidates
from .recovery_order import OrderPlanner
from .risk_joint_planner import RiskDecision
from .rollback_guard import rollback_waste


@dataclass(frozen=True)
class RetryDecision(RiskDecision):
    retry: dict | None = None


def _scope(state, source):
    g = state.graph
    return {source} | {v for v in g.get_affected_nodes(source)
                       if state.current_version_id(g.versions[v].node_id) == v}


def _failed(state, source):
    """A fresh version could not have been checked before it was committed."""
    batch = state.committed_batch(source)
    if not batch:
        return set()
    obs = state.observations
    return {v for v in set(batch.values()).intersection(_scope(state, source))
            if v != source and obs.get(v) == "fail" and state.is_usable(v)}


def _loss_at_risk(planner, state, op):
    """Expected loss of correct outputs, and of previous corrections only.

    Each triple shares all retained ancestors and verifier evidence. Rollback
    is an identity coupling. Both risks are unconditional (include P(commit)).
    """
    if not op.p_commit or op.candidate is None:
        return []
    previous = state.recovery_predecessors()
    after = op.candidate
    posterior = planner._belief(after.graph, state.observations)
    rows = []
    for t in planner.config.targets:
        current = state.current_version_id(t.logical_node_id)
        new = after.current_version_id(t.logical_node_id)
        if current not in previous or current == new or not state.is_usable(current):
            continue
        if not new or not after.is_usable(new):
            raise ArithmeticError("transaction committed an unavailable target")
        prior = previous[current]
        planner._visit()
        axes, p = posterior.joint_probabilities((prior, current, new))

        def mass(old_error):
            bits = {prior: old_error, current: 0, new: 1}
            return float(p[tuple(bits[v] for v in axes)]) * op.p_commit

        corrected, retained = mass(1), mass(0)
        rows.append(dict(target=t.logical_node_id, before=prior, current=current, new=new,
                         lost_correction=corrected, lost_correct=corrected+retained,
                         weight=t.error_loss))
    return rows


def _choose(options, mode, tol):
    # Listing the proposed retry first preserves it on a tie. Local-only
    # requires positive net gain over stopping. All scores exclude sunk costs.
    if mode == "stop":
        return options[1]
    pool = options[1:] if mode == "local" else options
    best = pool[0]
    for row in pool[1:]:
        if row["score"] < best["score"] - tol:
            best = row
    return best


class RetryPlanner(OrderPlanner):
    """Act only on last-stage single-source decisions, never on pair estimates."""
    def __init__(self, config, *, mode="preserve", **kwargs):
        if mode not in ("stop", "local", "total", "damage", "preserve"):
            raise ValueError("unknown retry mode")
        super().__init__(config, variant="safe", **kwargs)
        self.retry_mode = mode

    def _finish(self, state, plans, stop, templates, belief):
        d = super()._finish(state, plans, stop, templates, belief)
        if d.action_kind != "recover" or d.recovery_depth != 1:
            return d
        root = d.version_id
        failed = _failed(state, root)
        if not failed or feasible_candidates(state):
            return d
        ops = {op.version_id: op for op in templates}
        menu = {p.version_id: p for p in plans if p.kind == "recover"}
        menu[None] = stop
        initial = ops[root]
        full = _scope(state, root)
        budget = rollback_waste(state, initial)
        tol = 1e-12 * max(1., abs(stop.expected_total))
        choices = [root, None]
        for v in sorted(full.difference({root})):
            op = ops.get(v)
            if not op or not op.p_commit or op.spent > initial.spent + tol:
                continue
            if rollback_waste(state, op) > budget + tol:
                continue
            scope = _scope(state, v)
            if scope < full and failed.intersection(scope):
                choices.append(v)

        rows = []
        for v in choices:
            a, op = menu[v], ops.get(v)
            targets = _loss_at_risk(self, state, op) if op else []
            damage = math.fsum(x["weight"]*x["lost_correct"] for x in targets)
            preserve = math.fsum(x["weight"]*x["lost_correction"] for x in targets)
            penalty = {"total": a.expected_degradation, "damage": damage,
                       "preserve": preserve}.get(self.retry_mode, 0.)
            rows.append(dict(source=v, q=a.expected_total,
                             gain=stop.expected_total-a.expected_total,
                             total=a.expected_degradation, damage=damage, preserve=preserve,
                             spent=op.spent if op else 0., pc=op.p_commit if op else 0.,
                             rollback_spend=rollback_waste(state, op) if op else 0.,
                             width=len(_scope(state,v))-1 if op else 0,
                             targets=targets, score=a.expected_total+penalty))
        best = _choose(rows, self.retry_mode, tol)
        chosen = menu[best["source"]]
        detail = dict(mode=self.retry_mode, source=root, failed=sorted(failed),
                      options=rows, changed=chosen.version_id != root,
                      foregone_gain=chosen.expected_total-d.expected_total,
                      saved_risk=rows[0]["preserve"]-best["preserve"])
        out = replace(d, method="retry_"+self.retry_mode, version_id=chosen.version_id,
                      action_kind=chosen.kind, selected_plan=chosen,
                      expected_total=chosen.expected_total, cost_limit=None,
                      reason="retry_stop" if chosen.kind == "stop" else chosen.kind,
                      expected_degradation=chosen.expected_degradation,
                      search_states=self.states, recovery_replays=self.replays)
        return RetryDecision(**vars(out), retry=detail)
