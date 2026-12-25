"""Reuse paid conditional source distributions and defer spending to a baseline STOP."""
from dataclasses import replace
from math import fsum, isfinite

from .certificate_budget import BudgetPlanner
from .incremental import Incremental, IndexedMenu
from .joint_actions import recovery_candidates
from .joint_loss_distribution import JointLossDistribution, LossPair
from .objective import _partition
from .terminal import Terminal


def complement(root, part, p, config):
    """Recover the more probable label. Invalid probabilities trigger a fresh VE."""
    if not 0.<p<=.5 or root.version_id!=part.version_id:
        return None
    mass = {(z.old,z.new):z.probability for z in root.distribution.pairs}
    for z in part.distribution.pairs:
        k = z.old,z.new
        mass[k] = mass.get(k,0.)-p*z.probability
    if any(not isfinite(q) or q< -1e-12 for q in mass.values()):
        return None
    total = fsum(max(0.,q) for q in mass.values())
    if abs(total-(1.-p))>1e-12:
        return None
    dist = JointLossDistribution(tuple(LossPair(x,y,q/total) for (x,y),q in sorted(mass.items()) if q>0))
    return replace(root,distribution=dist,
                   expected_total=dist.expected_new+config.lambda_r*root.expected_recovery_cost)


class CapturedMenu(IndexedMenu):
    def _price(self,state,belief,template,config,limit):
        p,y,risk = super()._price(state,belief,template,config,limit)
        u = template.version_id
        self.engine.pending.setdefault(self.p.version,{})[u] = (
            template,p,y,risk,self.engine.roots_now[u])
        return p,y,risk


class Transfer(Terminal):
    """The physical meter and logical search balance are independently audited."""

    def __init__(self,config,*,mode="resume",**kw):
        if mode not in ("held","dual","spend","resume","both"):
            raise ValueError("unknown transfer mode")
        super().__init__(config,strategy="tables",**kw)
        self.mode = mode
        self.bank = 0
        self.released = False
        self.transfer = {}
        self.old_probe = None

    def _charge(self):
        self.meter += 1
        super()._charge()

    def _indexed(self,probe):
        return CapturedMenu(probe,self) if not self.released else super()._indexed(probe)

    def _unlock(self,reason):
        amount = self.bank
        if not amount or self.mode in ("held","dual"):
            return 0
        self.remaining += amount
        self.last["before"] += amount
        self.last.update(released=amount,reason_release=reason)
        self.bank = 0
        if self.mode!="spend":
            self.released = True
        return amount

    def _run(self,state):
        if self.bank and self.mode in ("resume","both"):
            usable,_ = _partition(state,self.config)
            if self.remaining<len({v for _,v in usable})+len(recovery_candidates(state)):
                self._unlock("forced")
        return super()._run(state)

    def _root_risk(self,state,template):
        u = template.version_id
        item = self.transfer.get(u)
        # Template identity is invalidated by StructuralReuse on any
        # non-verification, changed transaction, budget or evidence mismatch.
        if item is not None and item[0] is template:
            _,p,y,part,root = item
            actual = state.observations.get(self.old_probe)
            risk = None
            if actual==y:
                risk = part
            elif actual in ("pass","fail") and self.mode in ("dual","both"):
                risk = complement(root,part,p,self.config)
            if risk is not None:
                if self.remaining<1:
                    raise ArithmeticError("logical ledger underflow")
                self.remaining -= 1
                self.bank += 1
                self.last.setdefault("transfers",[]).append((u,actual!=y))
                self.receipts.append((template,risk))
                return risk
        return super()._root_risk(state,template)

    def _prepare(self,state,belief,templates,plans,stop,direct,eps,current,risks,targets,versions):
        self.roots_now = risks
        args = (self,state,belief,templates,plans,stop,direct,eps,current,risks,targets,versions)
        if self.mode=="spend":
            self._unlock("immediate")
        if (self.bank and versions and current.action_kind=="stop"
                and self.remaining<=direct+len(versions)+len(versions-targets)):
            self._unlock("tables")
        if self.released:
            return Terminal._prepare(*args)
        return BudgetPlanner._prepare(*args)

    def _extend(self,chosen):
        # No source was affordable. A non-STOP incumbent must not change.
        if chosen.kind=="stop":
            return self._unlock("sources")
        return 0

    def decide(self,state):
        before = self.remaining+self.bank
        previous = self.bank
        self.meter = 0
        self.receipts = []
        self.pending = {}
        # Skip Terminal.decide's floor reporting for the unmodified v19 prefix.
        d = Incremental.decide(self,state)
        self.old_probe = d.version_id if d.action_kind=="verify" else None
        self.transfer = self.pending.get(self.old_probe,{}) if not self.released else {}
        self.pending = {}
        self.roots_now = {}
        a = self.last
        saved = len(self.receipts)
        balance = self.remaining+self.bank
        if before-balance!=self.meter or previous+saved!=self.bank+a.get("released",0):
            raise ArithmeticError("physical meter or deferred credit discrepancy")
        a.update(bank_before=previous,bank=self.bank,saved=saved,meter=self.meter,
                 before=before,after=balance,base=a["base"]-saved)
        if a["base"]<0 or a["base"]+a["label"]+a["bounds"]!=self.meter:
            raise ArithmeticError("root debit discrepancy")
        return d
