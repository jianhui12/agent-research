"""Bounded V1R2 timing: compare a current check to one direct transaction."""
from dataclasses import dataclass, replace
import math

from .dynamic_sources import DynamicPlanner
from .joint_actions import verify_successors
from .joint_recheck import last_check
from .policy import feasible_candidates
from .recovery_risk import _operation_template
from .risk_joint_planner import RiskDecision, RiskJointPlanner, _order
from .rollback_menu import RollbackMenu


@dataclass(frozen=True)
class PathDecision(RiskDecision):
    paths: dict | None = None


class _Commit:
    """A single new graph and a fixed two-source conditional menu."""
    def __init__(self, p, state, direct, plans, child, current_check):
        self.p, self.child = p, child
        belief = p._belief(child.graph, child.observations)
        targets = {child.current_version_id(t.logical_node_id) for t in p.config.targets}
        feasible = set(feasible_candidates(child))
        new = sorted(v for v in feasible if v in targets and v not in state.graph.versions)
        sources, _ = p._pool(state, child, direct, plans, new, belief)
        self.checks = sorted(set(new) | ({current_check} & feasible))
        self.belief = belief
        self.operations = []
        for v in sources:
            op = _operation_template(child, v, p.max_recovery_replays)
            p._charge_replays(op.replays)
            self.operations.append(op)

    def blind(self, obs):
        p, child = self.p, self.child
        p._visit()
        loss = p._loss(child, p._belief(child.graph, obs))
        best, source = loss, None
        for op in self.operations:
            if op.candidate is None or not op.p_commit:
                continue
            post = p._belief(op.candidate.graph, obs)
            q = loss + p.config.lambda_r*op.spent + op.p_commit*(p._loss(op.candidate, post)-loss)
            if q < best - 1e-12:
                best, source = q, op.version_id
        return loss, best, source

    def value(self):
        p, child = self.p, self.child
        loss, best, source = self.blind(child.observations)
        choice, follow = None, ()
        for v in self.checks:
            weighted, actions = [], []
            for prob, s, y in verify_successors(child, v, self.belief):
                _, q, action = self.blind(s.observations)
                weighted.append((prob, q))
                actions.append((y, action))
            cost = p.config.lambda_v*child.graph.versions[v].verify_cost + p._mean(weighted)
            if cost < best - 1e-12:
                best, choice, follow = cost, v, tuple(actions)
        return loss, best, dict(check=choice, by_label=follow, blind=source,
                                sources=[op.version_id for op in self.operations])


class PathPlanner(DynamicPlanner):
    """Keep Z's verification and first-source ordering. Execute only the root."""
    def __init__(self, config, *, mode="adaptive", **kwargs):
        if mode not in ("commit", "blind", "adaptive"):
            raise ValueError("unknown path mode")
        super().__init__(config, **kwargs)
        self.mode = mode

    def _finish(self, state, plans, stop, templates, belief):
        z = RiskJointPlanner._decide_from_plans(self, state, plans, stop)
        if z.action_kind != "verify" or not last_check(state, z.version_id):
            return z
        roots = {v.version_id: v for v in plans if v.kind=="recover"}
        if not roots:
            return z
        r = min(roots.values(), key=_order)
        v = z.version_id
        ops = {o.version_id: o for o in templates}
        commit_menus, rollback_menus = {}, {}
        book = RollbackMenu(self, state, templates) if self.mode!="commit" else None

        def commit(u):
            if u not in commit_menus:
                commit_menus[u] = _Commit(self, state, roots[u], plans, ops[u].candidate, v)
            return commit_menus[u]

        def rollbacks(u):
            if u not in rollback_menus:
                rows = []
                if book is not None and ops[u].p_rollback:
                    for mass, s, outcome in self._branches(state, u):
                        if outcome.transaction_status != "rolled_back":
                            continue
                        left = s.budgets.recovery_remaining
                        prices = tuple(book.prices(left, s.recovery_results))
                        rows.append((mass, left, prices))
                    if not math.isclose(math.fsum(x[0] for x in rows), ops[u].p_rollback,
                                        rel_tol=1e-9, abs_tol=1e-10):
                        raise ArithmeticError("rollback mass mismatch")
                rollback_menus[u] = rows
            return rollback_menus[u]

        # The first check changes the evidence but not operation probabilities.
        # Its selected first recovery is fixed per label. The second one is not.
        labels = []
        continuation = dict(z.selected_plan.continuation)
        for prob, s, y in verify_successors(state, v, belief):
            obs = s.observations
            old_loss = self._loss(s, self._belief(s.graph, obs))
            u = continuation[y]
            gc = gb = 0.
            if u is not None:
                if ops[u].p_commit:
                    before, after, _ = commit(u).blind(obs)
                    gc = ops[u].p_commit*(before-after)
                gb = math.fsum(mass*(old_loss-book.best(prices,obs,old_loss)[0])
                               for mass, _, prices in rollbacks(u))
            labels.append((prob, obs, old_loss, y, u, gc, gb))
        verify_gain = self._mean([(p, gc+gb) for p, _, _, _, _, gc, gb in labels])
        qv = z.expected_total - verify_gain

        op = ops[r.version_id]
        cs, cb, info = 0., 0., {}
        if op.p_commit:
            cs, cb, info = commit(r.version_id).value()
        commit_gain = op.p_commit*(cs-cb)
        fee = self.config.lambda_v*state.graph.versions[v].verify_cost
        choices = []
        for mass, left, prices in rollbacks(r.version_id):
            blind, action = book.best(prices, state.observations, stop.expected_total)
            best = blind
            if self.mode == "adaptive" and prices:
                q = fee + self._mean([(p, book.best(prices, obs, loss)[0])
                                       for p, obs, loss, *_ in labels])
                if q < blind - 1e-12:
                    best, action = q, "verify"
            choices.append((mass, left, blind, best, action))
        loss = stop.expected_total
        # r.expected_total already contains all first-attempt expenditure.
        rebid = math.fsum(m*(loss-b) for m, _, b, _, _ in choices)
        recheck = math.fsum(m*(b-w) for m, _, b, w, _ in choices)
        qr = r.expected_total - commit_gain - rebid - recheck
        switch = qr < qv - 1e-12*max(1., abs(loss))
        selected = replace(r if switch else z.selected_plan, expected_total=qr if switch else qv)
        detail = dict(mode=self.mode, source=r.version_id, verify=v, q_verify=qv,
                      q_recover=qr, verify_base=z.expected_total, verify_gain=verify_gain,
                      verify_labels=[(p,y,u,gc,gb) for p,_,_,y,u,gc,gb in labels],
                      direct_base=r.expected_total, spent=op.spent, pc=op.p_commit,
                      commit_value=cb if op.p_commit else None, commit_gain=commit_gain,
                      rollback_value=loss-(rebid+recheck)/op.p_rollback if op.p_rollback else None,
                      rollback_direct_gain=rebid, rollback_check_gain=recheck,
                      rollback_paths=choices, switched=switch, commit_plan=info)
        d = replace(z, version_id=selected.version_id, reason=selected.kind,
                    action_kind=selected.kind, selected_plan=selected,
                    expected_total=selected.expected_total, method="path_"+self.mode,
                    expected_degradation=selected.expected_degradation,
                    cost_limit=None, recovery_depth=2, search_states=self.states,
                    recovery_replays=self.replays)
        result = PathDecision(**vars(d), paths=detail)
        return self._refine(state, result, ops, commit, rollbacks, book)

    def _refine(self, state, result, ops, commit, rollbacks, book):
        """Optionally revisit verification roots using this decision's menus."""
        return result
