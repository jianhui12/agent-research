"""Per-verifier interrupted construction with a rolling terminal-cost envelope."""
from math import inf

from .exact_belief import ExactLimitExceeded
from .incremental import Incremental
from .safe_screening import _law, _old_event, envelope, fail_interval, schedule
from .terminal_bounds import free_probe, terminal_floor


class Terminal(Incremental):
    """All modes keep the same paid-row maximizer and direct-menu reserve."""

    def __init__(self, config, *, strategy="terminal", **kwargs):
        if strategy not in ("tables","share","zero","leaf","terminal"):
            raise ValueError("unknown terminal strategy")
        super().__init__(config,variant="fast",**kwargs)
        self.strategy = strategy

    def decide(self, state):
        d = super().decide(state)
        a = self.last
        if a["forced"]:
            a.update(floor=0.,leaf=0.,first_floor=0.,rollback_terms=0,
                     terminal_gap=a["certificate"],stop_status="forced")
        else:
            if a["floor"] > d.expected_total+1e-8:
                raise ArithmeticError("floor above available plan")
            gap = max(0.,d.expected_total-a["floor"])
            a["terminal_gap"] = gap+1e-9*max(1.,d.baseline_cost)
            if d.action_kind=="stop":
                a["stop_status"] = ("terminal" if gap<=1e-8 else
                                    "local" if a["residual"]<=1e-8 else "open")
        return d

    def _finish_search(self, chosen, gap, share, room, state):
        if chosen.kind=="stop":
            return False
        if self.strategy=="tables":
            return self.calls>=share
        a = self.last
        floor = 0. if self.strategy=="zero" else a["leaf" if self.strategy=="leaf" else "floor"]
        # This is an allocation heuristic. The certificate itself is q-floor.
        full = max(0.,chosen.expected_total-floor)
        local = max(gap,self.closed_cap-(self.baseline-chosen.expected_total))
        future = 1.-min(1.,local/full) if full>1e-12 else 0.
        quota = max(1,int(max(0,room)//(1+state.budgets.verification_remaining+future)))
        a.update(quota=quota,future=future,early_cut=int(quota<=self.calls<share))
        return self.calls>=quota

    def _prepare(self, state, belief, templates, plans, stop, direct, eps, current,
                 risks, targets, versions):
        a = self.last
        self.baseline = stop.expected_total
        self.closed_cap = -inf
        a.update(terminal_floor(state,self.config,self.baseline,templates,risks,versions))
        room = self.remaining-direct
        width = len(versions)+len(versions-targets)
        a.update(width=width,objects=len(versions),opened=len(versions),partial=0)
        args = (state,belief,templates,plans,stop,direct,eps,current,risks,targets)
        if (versions and self.strategy in ("share","terminal") and current.action_kind=="stop"
                and self.baseline-a["floor"]<=1e-12):
            self.probes = [free_probe(state,self.config,v,risks,self.baseline) for v in sorted(versions)]
            upper = max(0.,max(p.upper for p in self.probes))
            a.update(opened=0,open_ids=[],closed_count=len(versions),partial=1,proved=1,
                     cells=[],reserve=direct,residual=upper,certificate=upper+eps)
            return current
        if not versions or room>=width+1 or self.strategy=="share":
            if room<width and versions:
                a["opened"] = 0
            return super()._prepare(*args,versions)
        # Construct only the tables that can be used with a paid source.
        gain = self.baseline-current.expected_total
        free = {v:free_probe(state,self.config,v,risks,self.baseline) for v in sorted(versions)}
        def priority(p):
            charge = 1+int(p.version not in targets)
            return (-max(0.,p.upper-gain)/charge,-p.lower,p.version)
        order = sorted(free.values(),key=priority)
        start = self.remaining
        opened = {}
        flat = {u:_law(r,False) for u,r in risks.items()}
        laws = None
        pi = {}

        def tighten(v,event,table):
            a = state.graph.versions[v]
            rows = {None:(0.,0.,0.)}
            for u,r in risks.items():
                cost = self.config.lambda_r*r.expected_recovery_cost
                d,lo,hi = free[v].rows[u]
                l,h = fail_interval(table[u],event,r.p_commit,d+cost,cost,
                                    a.verifier_sensitivity,a.verifier_specificity,pi[v])
                lo,hi = max(lo,l),min(hi,h)
                if v in opened:
                    _,x,y = opened[v].rows[u]
                    lo,hi = max(lo,x),min(hi,y)
                if lo>hi+1e-8:
                    raise ArithmeticError("disjoint valid intervals")
                rows[u] = d,min(lo,hi),max(lo,hi)
            return envelope(v,free[v].fee,rows)

        paid = 0
        for p in order:
            v = p.version
            fee = int(v not in targets)
            if p.upper<gain-eps or self.remaining-direct<fee+1:
                continue
            # Cache hits at target versions are free. For other versions
            # keep one source purchase per opened live object when possible.
            if fee and self.remaining-direct<fee+1+len(opened):
                continue
            pi[v] = belief.marginal(v)
            paid += fee
            opened[v] = tighten(v,{None:pi[v]},flat)
        for p in sorted(opened.values(),key=priority):
            if self.remaining-direct<=len(opened):
                break
            if p.upper<gain-eps:
                continue
            if laws is None:
                laws = {u:_law(r,True) for u,r in risks.items()}
            self.extra += 1
            try:
                event = _old_event(state,self.config,belief,p.version)
                opened[p.version] = tighten(p.version,event,laws)
            except ExactLimitExceeded:
                self.fallbacks += 1
        if start-self.remaining!=paid+self.extra or self.remaining<min(direct,start):
            raise ArithmeticError("partial opening ledger")
        self.probes = list(opened.values())
        schedule(self.probes,"lower",self.rng)
        closed = [p for v,p in free.items() if v not in opened]
        self.closed_cap = max((p.upper for p in closed),default=-inf)
        a.update(bounds=start-self.remaining,opened=len(opened),marginals=paid,
                 partial=1,open_ids=sorted(opened),closed_count=len(closed))
        d = self._search(*args)
        # Watch and the independent offline oracle receive the complete
        # mixed envelope, including all unopened competitors.
        self.probes.extend(closed)
        missing = max(0.,self.closed_cap-(self.baseline-d.expected_total))
        a["residual"] = max(a["residual"],missing)
        a["certificate"] = a["residual"]+eps
        if a["first"] is not None:
            a["gap1"] = max(a["gap1"],self.closed_cap-self._first_priced_gain)
        if missing>eps and not opened:
            a["blocked"] = True
        return d
