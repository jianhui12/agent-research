"""At most one extra verification root. Keep the recovery-first tree fixed."""
from dataclasses import dataclass, replace
from itertools import combinations
import math

from .adaptive_paths import PathDecision, PathPlanner
from .joint_actions import recovery_source_cost
from .joint_recheck import last_check
from .policy import feasible_candidates
from .risk_joint_planner import RiskPlan, _order
from .rollback_guard import rollback_waste


@dataclass(frozen=True)
class BoundaryDecision(PathDecision):
    boundary: dict | None = None


def _pairs(state, targets, ops):
    """Distinct terminal outputs can be attempted in sequence even on rollback."""
    left = state.budgets.recovery_remaining
    leaves = []
    for t in targets:
        u = state.current_version_id(t.logical_node_id)
        if u in ops and ops[u].p_commit and not _width(state, u):
            leaves.append(u)
    for u, v in combinations(sorted(set(leaves)), 2):
        if recovery_source_cost(state, v) <= left - recovery_source_cost(state, u):
            yield u, v


def _width(state, u):
    g = state.graph
    return sum(state.current_version_id(g.versions[v].node_id) == v
               for v in g.get_affected_nodes(u))


def _pair_cost(menu, pairs):
    # Linearity of target losses; independence of the two errors is unnecessary.
    loss = menu[None].expected_total
    return min(((menu[u].expected_total + menu[v].expected_total - loss, u, v)
                for u, v in pairs if max(menu[u].expected_total,
                                         menu[v].expected_total) < loss),
               default=(math.inf, None, None))


def _guard(qr, qv, stop, wr, wv, unit, slack, tol):
    return (qr < qv - tol and qv < stop - tol and wr > unit + tol
            and wr > wv + tol and qv - qr <= slack + tol)


class BoundaryPlanner(PathPlanner):
    """Bounded reranking using observable labels, with first-transaction exposure."""
    def __init__(self, config, *, rule="safe", **kwargs):
        if rule not in ("tail", "single", "fixed", "near", "safe"):
            raise ValueError("unknown boundary rule")
        super().__init__(config, mode="adaptive", **kwargs)
        self.rule = rule

    def decide(self, state):
        self.menus = {}
        try:
            return super().decide(state)
        finally:
            self.menus.clear()

    def _label_menu(self, v, prob, label, options):
        # Keep even actions dominated at depth one. No state copies or hidden labels.
        if self.rule != "tail":
            self.menus.setdefault(v, []).append(
                (prob, label, {a.version_id: a for a in options}))

    def _finish(self, state, plans, stop, templates, belief):
        d = super()._finish(state, plans, stop, templates, belief)
        if not templates or feasible_candidates(state):
            return d
        ops = {op.version_id: op for op in templates}
        menu = {a.version_id: a for a in (stop, *plans)}
        q, u, v = _pair_cost(menu, _pairs(state, self.config.targets, ops))
        if q >= d.expected_total - 1e-12 * max(1., abs(stop.expected_total)):
            return d
        q, u, v, info = self._sequence(state, ops, menu, (q, u, v), None)
        first = replace(menu[u], expected_total=q)
        detail = dict(tail=[u, v], original_q=d.expected_total)
        if info is not None:
            detail["order"] = info
        return self._output(d, first, detail)

    def _sequence(self, state, ops, menu, pair, context):
        """Optional refinement only where a two-terminal plan already won."""
        return (*pair, None)

    def _output(self, d, first, evidence):
        # expected_degradation describes only the first planned transaction.
        values = dict(vars(d), version_id=first.version_id, reason=first.kind,
                      selected_plan=first, action_kind=first.kind,
                      expected_total=first.expected_total, method="boundary_"+self.rule,
                      expected_degradation=first.expected_degradation, recovery_depth=2,
                      search_states=self.states, recovery_replays=self.replays, cost_limit=None)
        return BoundaryDecision(**values, boundary=evidence)

    def _refine(self, state, result, ops, commit, rollbacks, book):
        if self.rule == "tail":
            return result
        e = result.paths
        v, r = e["verify"], e["source"]
        qr, stop = e["q_recover"], result.baseline_cost
        tol = 1e-12 * max(1., abs(stop))
        pairs = tuple(_pairs(state, self.config.targets, ops))
        waste = {u: rollback_waste(state, op) if _width(state, u) >= 2 else 0.
                 for u, op in ops.items()}
        waste[None] = 0.
        unit, wr = recovery_source_cost(state, r), waste[r]

        def fee(w):
            return self.config.lambda_v * state.graph.versions[w].verify_cost

        def screen(w):
            return fee(w) + self._mean([
                (p, min(min(a.expected_total for a in menu.values()),
                        _pair_cost(menu, pairs)[0]))
                for p, _, menu in self.menus[w]])

        # For the incumbent, reuse its already evaluated continuation by label.
        old = {y: (u, gc + gb) for _, y, u, gc, gb in e["verify_labels"]}

        orders = []

        def evaluate(w):
            rows, risks, actions, exposure = [], [], [], []
            for prob, label, menu in self.menus[w]:
                self._visit()
                if w == v:
                    u, gain = old[label]
                else:
                    u = min(menu.values(), key=_order).version_id
                    gain = 0.
                    if u is not None:
                        obs = dict(state.observations)
                        obs[w] = label
                        if ops[u].p_commit:
                            before, after, _ = commit(u).blind(obs)
                            gain = ops[u].p_commit * (before - after)
                        loss = menu[None].expected_total
                        gain += math.fsum(
                            m * (loss - book.best(prices, obs, loss)[0])
                            for m, _, prices in rollbacks(u))
                q = menu[u].expected_total - gain
                pair, a, b = _pair_cost(menu, pairs)
                second = None
                if pair < q - tol:
                    q, u, second, info = self._sequence(
                        state, ops, menu, (pair, a, b), (w, label))
                    if info is not None:
                        orders.append((w, label, info))
                rows.append((prob, q))
                risks.append((prob, menu[u].expected_degradation))
                actions.append((label, u, second))
                exposure.append((prob, waste[u]))
            plan = RiskPlan("verify", w, fee(w)+self._mean(rows), self._mean(risks),
                            tuple((y, u) for y, u, _ in actions))
            return plan, self._mean(exposure), actions

        original = evaluate(v)
        candidates = [original]
        alt = preview = None
        if self.rule != "single":
            options = [(screen(w), w) for w in self.menus
                       if w != v and last_check(state, w)]
            if options:
                preview, alt = min(options, key=lambda x: (round(x[0], 12), x[1]))
        q0 = original[0].expected_total
        close = abs(q0 - qr) <= fee(v) + tol
        promising = preview is not None and preview <= min(q0, qr) + fee(v) + tol
        exposed = qr < q0 - tol and wr > unit + tol and wr > original[1] + tol
        if alt is not None and (self.rule == "fixed" or close or promising or exposed):
            candidates.append(evaluate(alt))

        best, wv, _ = original
        if len(candidates) == 2 and candidates[1][0].expected_total < q0 - tol:
            best, wv, _ = candidates[1]
        qv = best.expected_total
        slack = max(fee(v), self.config.lambda_r * wr)
        veto = self.rule == "safe" and _guard(qr, qv, stop, wr, wv, unit, slack, tol)
        direct = qr < qv - tol and not veto
        if direct and not e["switched"]:
            raise ArithmeticError("expanding verification cannot create a recovery")
        first = result.selected_plan if direct else best
        detail = dict(original=v, rival=alt, preview=preview, close=close,
                      promising=promising, exposed=exposed, expanded=len(candidates)==2,
                      options=[(a.version_id, a.expected_total, w, by_label)
                               for a, w, by_label in candidates],
                      q_verify=qv, verify=best.version_id, q_recover=qr,
                      wr=wr, wv=wv, unit=unit, slack=slack, veto=veto,
                      changed=(result.action_kind, result.version_id)
                              != (first.kind, first.version_id))
        if orders:
            detail["orders"] = orders
        return self._output(result, first, detail)
