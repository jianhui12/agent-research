"""Two recovery transactions after a failed check of a committed output."""
from dataclasses import dataclass, replace

from .joint_actions import recovery_candidates, recovery_source_cost
from .policy import feasible_candidates
from .recovery_order import OrderPlanner, _signature
from .recovery_risk import _operation_template
from .retry_preservation import _scope
from .risk_joint_planner import RiskDecision


@dataclass(frozen=True)
class CrossDecision(RiskDecision):
    cross: dict | None = None


def _alarms(state):
    obs = state.observations
    return {v for v in state.recovery_predecessors()
            if obs.get(v) == "fail" and state.is_usable(v)}


def _alarm_test(state, belief, alarms, scope, spent):
    """Cap expected expenditure on wide responses to entirely false alarms."""
    hit = sorted(alarms.intersection(scope))
    if not hit:
        return None
    axes, joint = belief.joint_probabilities(hit)
    p = float(joint[(0,)*len(axes)])
    limit = min(recovery_source_cost(state, v) for v in hit)
    return dict(hit=hit, all_false=p, exposure=p*spent, cap=limit,
                veto=len(scope) >= 3 and p*spent > limit + 1e-12)


def _undo(planner, root, mid, end, posterior):
    """Disjoint loss of pre-existing and first-step corrections at the endpoint."""
    pred = root.recovery_predecessors()
    prior = fresh = 0.
    for t in planner.config.targets:
        a, b, c = (s.current_version_id(t.logical_node_id) for s in (root, mid, end))
        if not a or not root.is_usable(a) or a == c:
            continue
        if not end.is_usable(c):
            raise ArithmeticError("unavailable terminal target")

        def mass(x, y):
            planner._visit()
            axes, p = posterior.joint_probabilities((x, y, c))
            bits = {x: 1, y: 0, c: 1}
            return t.error_loss * float(p[tuple(bits[v] for v in axes)])

        if a in pred:
            prior += mass(pred[a], a)
        if a != b and b != c:
            fresh += mass(a, b)
    return prior, fresh


class CrossPlanner(OrderPlanner):
    """Rank the first action. The next decision remains a fresh rolling search."""
    def __init__(self, config, *, rule="signal", **kwargs):
        if rule not in ("single", "narrow", "horizon", "protect", "signal"):
            raise ValueError("unknown cross-source rule")
        super().__init__(config, variant="safe", **kwargs)
        self.cross_rule = rule

    def _value(self, q, prior, fresh):
        protect = self.cross_rule in ("single", "protect", "signal")
        return dict(q=q, prior=prior, fresh=fresh, score=q+(prior+fresh if protect else 0.))

    def _tail(self, root, mid):
        self._visit()
        belief = self._belief(mid.graph, mid.observations)
        loss = self._loss(mid, belief)
        r0, f0 = _undo(self, root, mid, mid, belief)
        best = dict(second=None, width=0, spent=0., pc=0., **self._value(loss, r0, f0))
        if self.cross_rule == "single":
            return best
        alarms = _alarms(mid)
        vetoed = []
        for v in recovery_candidates(mid):
            scope = _scope(mid, v)
            if self.cross_rule == "narrow" and len(scope) >= 3:
                continue
            self._visit()
            op = _operation_template(mid, v, self.max_recovery_replays)
            self._charge_replays(op.replays)
            if not op.p_commit:
                continue
            test = _alarm_test(mid, belief, alarms, scope, op.spent)
            if self.cross_rule == "signal" and test and test["veto"]:
                vetoed.append(v)
                continue
            final = op.candidate
            post = self._belief(final.graph, final.observations)
            pc = op.p_commit
            q = loss + self.config.lambda_r*op.spent + pc*(self._loss(final, post)-loss)
            if q >= best["score"] - 1e-12:
                continue  # nonnegative risk, STOP wins ties
            r, f = _undo(self, root, mid, final, post)
            price = self._value(q, r0+pc*(r-r0), f0+pc*(f-f0))
            if price["score"] < best["score"] - 1e-12:
                best = dict(second=v, width=len(scope)-1, spent=op.spent, pc=pc, **price)
        return dict(best, vetoed=vetoed)

    def _price(self, state, v):
        branches = []
        for prob, child, outcome in self._branches(state, v):
            # Even identical rollback graphs may have different budgets
            # and different known execution outcomes.
            tail = self._tail(state, child)
            branches.append(dict(prob=prob, status=outcome.transaction_status,
                                 events=_signature(outcome), first_fee=outcome.recovery_spent,
                                 **tail))

        def mean(key):
            return self._mean([(x["prob"], x[key]) for x in branches])
        q = self.config.lambda_r*mean("first_fee") + mean("q")
        return dict(source=v, branches=branches, **self._value(q, mean("prior"), mean("fresh")))

    def _finish(self, state, plans, stop, templates, belief):
        d = super()._finish(state, plans, stop, templates, belief)
        if d.action_kind != "recover" or d.recovery_depth != 1 or feasible_candidates(state):
            return d
        root = d.version_id
        alarms = _alarms(state)
        failed = alarms.intersection(_scope(state, root))
        if not failed:
            return d
        ops = {op.version_id: op for op in templates}
        menu = {p.version_id: p for p in plans if p.kind == "recover"}
        menu[None] = stop
        tol = 1e-12*max(1., abs(stop.expected_total))
        best = dict(source=None, branches=[], **self._value(stop.expected_total, 0., 0.))
        rows = [best]
        for v in [root, *sorted(set(ops)-{root})]:
            op, scope = ops[v], _scope(state, v)
            if not op.p_commit or failed.isdisjoint(scope):
                continue
            test = _alarm_test(state, belief, alarms, scope, op.spent)
            veto = self.cross_rule == "signal" and test["veto"]
            row = dict(self._price(state, v), width=len(scope)-1, test=test,
                       veto=veto, single_q=menu[v].expected_total)
            rows.append(row)
            if not veto and (row["score"] < best["score"]-tol or
                             (v == root and row["score"] <= best["score"]+tol)):
                best = row
        plan = replace(menu[best["source"]], expected_total=best["q"])
        info = dict(original=root, failed=sorted(failed), rule=self.cross_rule,
                    p_error={v: float(belief.marginal(v)) for v in sorted(failed)},
                    changed=plan.version_id != root, options=rows)
        out = dict(vars(d), action_kind=plan.kind, version_id=plan.version_id,
                   selected_plan=plan, method="cross_"+self.cross_rule, cost_limit=None,
                   expected_total=plan.expected_total, expected_degradation=plan.expected_degradation,
                   recovery_depth=1 if self.cross_rule == "single" else 2,
                   reason="cross_stop" if plan.kind == "stop" else plan.kind,
                   search_states=self.states, recovery_replays=self.replays)
        return CrossDecision(**out, cross=info)
