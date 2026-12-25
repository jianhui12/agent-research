"""Incremental, query-identical implementation of v0.9.18 cert."""
from math import inf

from .certificate_index import Winners, ResidualIndex
from .incremental_inference import PricedMenu, StructuralReuse
from .interruptible import Interruptible
from .risk_joint_planner import RiskPlan, _order


def branch_key(gain, harm, u):
    return -round(gain,12),round(harm,12),u is not None,u or ""


class IndexedMenu(PricedMenu):
    def __init__(self, probe, engine):
        super().__init__(probe,engine)
        self.index = ResidualIndex(probe)
        self.top = [branch_key(0.,0.,None)]*2
        self.ids = [None,None]
        self.changed = False

    @property
    def upper(self):
        return -self.index.key[0]

    def _updated(self, u, x, y):
        self.index.delete(u,x,y)
        self.changed = False
        for i,value in enumerate((x,y)):
            key = branch_key(value,self.harm[u][i],u)
            if key < self.top[i]:
                self.top[i] = key
                self.ids[i] = u
                self.changed = True

    def winner(self, baseline):
        f,p = self.ids
        if f==p:
            return None
        q = baseline+self.p.fee-self.exact[f]-(self.p.rows[p][0]-self.exact[p])
        return RiskPlan("verify",self.p.version,q,self.harm[f][0]+self.harm[p][1],
                        (("pass",p),("fail",f)))


class Incremental(StructuralReuse, Interruptible):
    def __init__(self, config, *, variant="fast", **kwargs):
        if variant not in ("index","view","reuse","fast"):
            raise ValueError("unknown incremental variant")
        super().__init__(config,ordering="cert",**kwargs)
        self.variant = variant

    def _menu(self, probe):
        return PricedMenu(probe,self)

    def _indexed(self, probe):
        return IndexedMenu(probe,self)

    def _extend(self, chosen):
        return 0

    def _finish_search(self, chosen, gap, share, room, state):
        return self.calls >= share and chosen.kind != "stop"

    def _search(self, state, belief, templates, plans, stop, direct, eps, current, risks, targets):
        if self.variant=="reuse":
            return super()._search(state,belief,templates,plans,stop,direct,eps,current,risks,targets)
        a = self.last
        menus = [self._indexed(p) for p in self.probes]
        left = self.remaining
        share = max(1,int(max(0,left-direct)//(1+state.budgets.verification_remaining)))
        a.update(share=share,cells=[],reserve=direct)
        choices = [None]*len(menus)+[current.selected_plan]
        live = Winners([(-m.upper,-m.p.lower,i) for i,m in enumerate(menus)])
        ranked = Winners([(inf,)]*len(menus)+[(*_order(choices[-1]),len(menus))])
        tol = 1e-12*max(1.,abs(stop.expected_total))
        changed = 0
        touched = set()
        while True:
            chosen = choices[ranked.top[-1]]
            gain = stop.expected_total-chosen.expected_total
            cap = -live.top[0]
            gap = max(0.,cap-gain)
            if cap < gain-eps:
                break
            if self.remaining<=direct:
                left += self._extend(chosen)
            if self.remaining<=direct:
                a["blocked"] = True
                break
            if self._finish_search(chosen, gap, share, left-direct, state):
                break
            # At query zero v0.9.18 uses the original lower-bound schedule.
            i = (live.top[-1] if self.calls else
                 next(j for j,m in enumerate(menus) if m.upper>=gain-eps))
            m = menus[i]
            v,u = m.p.version,m.index.key[2]
            self._visit()
            touched.add(i)
            before = self.remaining
            value = m.query(state,belief,templates[u],risks[u],self.config,self.max_factor_variables)
            if before-self.remaining!=1 or self.remaining<direct:
                raise ArithmeticError("query accounting or continuation reserve")
            self.calls += 1
            a["cells"].append((v,u,value))
            live.set(i,(-m.upper,-m.p.lower,i))
            if m.changed:
                changed += 1
                plan = choices[i] = m.winner(stop.expected_total)
                ranked.set(i, (*_order(plan),i) if plan is not None and
                           plan.expected_total<stop.expected_total-tol else (inf,))
            if self.calls==1:
                first = choices[ranked.top[-1]]
                self._first_priced_gain = stop.expected_total-first.expected_total
                a.update(first=first.kind,
                         gap1=max(0.,-live.top[0]-(stop.expected_total-first.expected_total)))
        # Preserve the original evaluated-plan frontier in the public result.
        final = self._decide_from_plans(state,plans+[p for p in choices[:-1] if p is not None],stop)
        if final.selected_plan != chosen:
            raise ArithmeticError("incremental root order changed")
        a.update(label=left-self.remaining, used=len(touched), residual=gap, certificate=gap+eps,
                 unfinished=sum(bool(menus[i].index.data) for i in touched),
                 live=sum(menus[i].upper>gain+eps for i in touched),
                 queried=self.calls,updates=changed)
        return final
