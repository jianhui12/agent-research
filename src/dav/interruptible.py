"""Partial exact response menus for risk-neutral rolling V1R1."""
from math import inf

from .certificate_budget import BudgetPlanner
from .joint_actions import verify_successors
from .recovery_risk import _conditional_risk
from .risk_joint_planner import RiskPlan


ORDERS = ("atomic", "serial", "random", "cert")


def unresolved(rows, exact, fee):
    """One cap for each missing source. Include all known/unknown pairs.

    rows[u]=(direct,fail_low,fail_high), exact[u]=weighted fail gain.
    STOP is in both maps, so each missing source has a distinct partner.
    """
    fail, passed = [], []
    for u, (d, lo, hi) in rows.items():
        fail.append((u, exact.get(u, hi)))
        passed.append((u, d-exact.get(u, lo)))
    fail.sort(key=lambda x: -x[1])
    passed.sort(key=lambda x: -x[1])

    def other(values, u):
        return values[int(values[0][0] == u)][1]

    return {u: max(hi+other(passed, u), d-lo+other(fail, u))-fee
            for u, (d, lo, hi) in rows.items() if u not in exact}


class PartialMenu:
    def __init__(self, probe):
        self.p = probe
        self.exact = {None: 0.}
        self.harm = {None: (0.,0.)}
        self.caps = {u:h for u,h in probe.possible.items() if u is not None}
        self.branch = None

    @property
    def upper(self):
        return max(self.caps.values(), default=-inf)

    def _price(self, state, belief, template, config, limit):
        if self.branch is None:
            self.branch = min(verify_successors(state, self.p.version, belief),
                              key=lambda x: x[0])
        prob, child, label = self.branch
        return prob, label, _conditional_risk(child, template, config, limit)

    def query(self, state, belief, template, root_risk, config, limit):
        """One elimination. The selected branch includes the old loss too."""
        u = template.version_id
        if u in self.exact:
            raise ArithmeticError("repeated query")
        prob, label, risk = self._price(state, belief, template, config, limit)
        # All values are weighted, including degradation. No division by q.
        part = prob*(risk.distribution.expected_old-risk.expected_total)
        harm = prob*risk.distribution.expected_degradation
        other = root_risk.distribution.expected_degradation-harm
        d, lo, hi = self.p.rows[u]
        x = part if label == "fail" else d-part
        if not lo-1e-8 <= x <= hi+1e-8 or other < -1e-8:
            raise ArithmeticError("invalid complement")
        self.exact[u] = x
        self.harm[u] = (harm, max(0., other)) if label=="fail" else (max(0., other), harm)
        self._updated(u, x, d-x)
        return x

    def _updated(self, u, x, y):
        # Branch caps shrink even when the newly solved source is a loser.
        self.caps = unresolved(self.p.rows, self.exact, self.p.fee)

    def best(self, baseline):
        # For risk-neutral value the branches separate. If both prefer the
        # same source, direct recovery wins. Tied minimizers may differ from Z.
        def contribution(u, i):
            return self.exact[u] if not i else self.p.rows[u][0]-self.exact[u]
        def pick(i):
            return min(self.exact, key=lambda u: (-round(contribution(u,i),12),
                       round(self.harm[u][i],12), u is not None, u or ""))
        f, p = pick(0), pick(1)
        if f == p:
            return None
        q = baseline+self.p.fee-contribution(f,0)-contribution(p,1)
        return RiskPlan("verify", self.p.version, q, self.harm[f][0]+self.harm[p][1],
                        (("pass",p),("fail",f)))


class Interruptible(BudgetPlanner):
    """Same root, tariffs and continuation reserve. Only conditional search changes."""

    def __init__(self, config, *, ordering="cert", **kwargs):
        if ordering not in ORDERS:
            raise ValueError("unknown order")
        super().__init__(config, mode="joint", **kwargs)
        self.ordering = ordering

    def _menu(self, probe):
        return PartialMenu(probe)

    def _search(self, state, belief, templates, plans, stop, direct, eps, current, risks, targets):
        a = self.last
        menus = [self._menu(p) for p in self.probes]
        initial = self.remaining
        room = max(0, initial-direct)
        share = max(1, int(room//(1+state.budgets.verification_remaining)))
        a.update(share=share, cells=[], reserve=direct)
        seen = set()
        touched = {}
        best_plans = {}
        while True:
            g = stop.expected_total-current.expected_total
            eligible = [m for m in menus if m.upper >= g-eps]
            cap = max((m.upper for m in menus), default=-inf)
            gap = max(0., cap-g)
            if not eligible:
                break
            if self.remaining <= direct:
                a["blocked"] = True
                break
            if self.calls >= share and current.action_kind != "stop":
                break
            # First visit the highest lower bound. Then resolve the largest
            # remaining possible improvement (even across different probes).
            if self.ordering in ("serial","atomic") or not self.calls:
                m = eligible[0]
            else:
                m = max(eligible, key=lambda x: (x.upper,x.p.lower))
            v = m.p.version
            active = sorted(u for u,h in m.caps.items() if h >= g-eps)
            if self.ordering == "atomic":
                # Same one-label price for a whole probe. No partial purchase.
                if self.remaining-direct < len(active):
                    a["blocked"] = True
                    break
                if self.calls and self.calls+len(active)>share and current.action_kind!="stop":
                    break
                buy = active
            elif self.ordering == "serial":
                buy = active[:1]
            elif self.ordering == "random":
                buy = [self.rng.choice(active)]
            else:
                buy = [min(active, key=lambda u: (-m.caps[u],
                       -(m.p.rows[u][2]-m.p.rows[u][1]),u))]
            seen.add(v)
            for u in buy:
                self._visit()
                before = self.remaining
                value = m.query(state, belief, templates[u], risks[u], self.config,
                                self.max_factor_variables)
                if before-self.remaining != 1 or self.remaining < direct:
                    raise ArithmeticError("source tariff or reserve")
                self.calls += 1
                a["cells"].append((v,u,value))
            # Keep one executable best plan per probe. It only uses paid rows.
            plan = m.best(stop.expected_total)
            if plan is not None:
                best_plans[v] = plan
            else:
                best_plans.pop(v, None)
            current = self._decide_from_plans(state, plans+list(best_plans.values()), stop)
            touched[v] = len(m.caps)
            if a["first"] is None:
                a["first"] = current.action_kind
                a["gap1"] = max(0., max(x.upper for x in menus)
                                - (stop.expected_total-current.expected_total))
        a.update(label=initial-self.remaining, used=len(seen), residual=gap, certificate=gap+eps,
                 unfinished=sum(k>0 for k in touched.values()),
                 live=sum(bool(m.exact.keys()-{None}) and m.upper > g+eps for m in menus),
                 queried=self.calls)
        return current
