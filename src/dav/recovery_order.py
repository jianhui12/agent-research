"""Conditional two-transaction orders for a winning two-terminal plan."""
from dataclasses import replace

from .boundary_search import BoundaryPlanner, _width
from .joint_actions import recovery_candidates, recovery_source_cost
from .risk_joint_planner import _order


def _cover(state, ops, menu, leaves, narrow):
    """One feasible upstream that would also replace exactly one planned leaf."""
    options = []
    for u, op in ops.items():
        if u in leaves or not op.p_commit or op.candidate is None:
            continue
        if menu[u].expected_total >= menu[None].expected_total:
            continue
        hit = set(leaves).intersection(state.graph.get_affected_nodes(u))
        if len(hit) != 1 or (narrow and _width(state, u) > 1):
            continue
        covered, = hit
        other = next(v for v in leaves if v != covered)
        options.append((_order(menu[u]), u, covered, other))
    return min(options)[1:] if options else None


def _signature(outcome):
    # Keys and results are observable in both the replay and the execution.
    return [(e.action, e.version_id, e.outcome) for e in outcome.events
            if e.outcome in ("succeeded", "failed")]


class OrderPlanner(BoundaryPlanner):
    """Preserve v0.9.11 until a two-leaf plan wins. Never lock in the next action."""
    def __init__(self, config, *, variant="safe", **kwargs):
        if variant not in ("tail", "leaf", "up", "joint", "safe"):
            raise ValueError("unknown order variant")
        super().__init__(config, rule="safe", **kwargs)
        self.variant = variant

    def _output(self, d, first, evidence):
        x = super()._output(d, first, evidence)
        return replace(x, method="order_"+self.variant)

    def _conditional(self, state, first, sources):
        """Price each observed first result before averaging. Update version IDs."""
        weighted, branch_plan = [], []
        for mass, child, outcome in self._branches(state, first):
            self._visit()
            belief = self._belief(child.graph, child.observations)
            loss = self._loss(child, belief)
            best, second = loss, None
            legal = set(recovery_candidates(child))
            for v in sources:
                if v == first:
                    continue
                current = child.current_version_id(state.graph.versions[v].node_id)
                if current not in legal:
                    continue
                # Never reuse a transition across distinct operation histories.
                q = self._terminal_recovery(child, current, {}, loss)
                if q < best - 1e-12 * max(1., abs(loss)):
                    best, second = q, current
            cost = self.config.lambda_r * outcome.recovery_spent + best
            weighted.append((mass, cost))
            branch_plan.append(dict(events=_signature(outcome), mass=mass, cost=cost,
                                    status=outcome.transaction_status, second=second))
        return self._mean(weighted), branch_plan

    def _sequence(self, state, ops, menu, pair, context):
        if context is not None and self.variant == "tail":
            return (*pair, None)
        q0, a, b = pair
        cover = _cover(state, ops, menu, (a, b), self.variant == "safe")
        info = dict(leaves=[a, b], leaf_cost=q0, cover=cover, improved=False)
        if cover is None:
            return (*pair, info)
        up, covered, other = cover
        tol = 1e-12 * max(1., abs(menu[None].expected_total))
        info["width"] = _width(state, up)
        if self.variant in ("tail", "leaf", "up"):
            # The independent terminal is untouched by every operation of up.
            # The combined full-success path must fit, in the chosen order.
            if self.variant == "leaf":
                first, second = other, up
                left = state.budgets.recovery_remaining - recovery_source_cost(state, other)
                fits = True
                commit = next(o for _, _, o in self._branches(state, up)
                              if o.transaction_status == "committed")
                for event in commit.events:
                    if event.cost > left:
                        fits = False
                        break
                    left -= event.cost
            else:
                first, second = up, other
                left = ops[up].candidate.budgets.recovery_remaining
                fits = recovery_source_cost(state, other) <= left
            if not fits:
                return (*pair, info)
            q = menu[up].expected_total + menu[other].expected_total - menu[None].expected_total
            info["fixed_cost"] = q
            if q < q0 - tol:
                info["improved"] = True
                return q, first, second, info
            return (*pair, info)

        # Condition on the label used for pricing, not on latent correctness.
        root = state
        if context is not None:
            root = state.fork()
            root.record_verification(*context)
        sources = (up, covered, other)
        best, first, second = pair
        info["conditional_costs"] = {}
        for u in sources:
            q, branches = self._conditional(root, u, sources)
            info["conditional_costs"][u] = q
            if q < best - tol:
                best, first, second = q, u, None
                info.update(improved=True, branches=branches)
        if min(info["conditional_costs"][a], info["conditional_costs"][b]) > q0 + 1e-8:
            raise ArithmeticError("conditional order lost the feasible two-leaf plan")
        return best, first, second, info
