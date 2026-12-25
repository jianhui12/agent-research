"""Exact labeled-prefix planning with one optional subsequent transaction.

Scope: current, usable, laminar replay DAGs. No additional verification between
the two modeled recoveries. Execution remains fully receding horizon.
"""
from collections import defaultdict
from copy import copy
from math import fsum, isclose
from types import SimpleNamespace
import numpy as np
from .joint_actions import recover_successors
from .pair_moments import Law, Rolling
from .pair_v0927 import spectrum, levels, promote, size
from .pair_v0928 import horizon
from .rollback_menu import RollbackMenu


def scopes(s, sources):
    if s.recovery_semantics != "transactional":
        raise ValueError("transactional recovery required")
    g=s.graph
    nodes=set()
    for logical in g.logical_nodes.values():
        v=logical.current_version_id
        if v is None or not s.is_usable(v):
            raise ValueError("all current versions must be usable")
        if g.graph.in_degree(v) and g.versions[v].metadata.get("repair_mode")!="replay":
            raise ValueError("derived nodes must replay their parents")
        nodes.add(v)
    cover={u:({u}|g.get_affected_nodes(u)) & nodes for u in sources}
    for a in cover.values():
        for b in cover.values():
            if a & b and not (a<=b or b<=a):
                raise ValueError("non-laminar transaction scopes")
    return cover


class ContinuationLaw(Law):
    """Compile conditional prices at the time of the usual operation replay."""
    def __init__(self,s,c,vs,sources):
        cover=scopes(s,sources)
        captures={}
        def capture(state,u,limit):
            parts=[]
            spend=[]
            candidate=None
            pc=0.
            for p,child,event,count in recover_successors(state,u,max_recovery_replays=limit):
                spend.append(p*event.recovery_spent)
                if event.transaction_status=="committed":
                    if candidate is not None:
                        raise ArithmeticError("multiple commit paths")
                    pc,candidate=p,child
                elif event.transaction_status!="rolled_back":
                    raise ArithmeticError("non-transactional branch")
                # Only actual operational evidence, including earlier actions.
                parts.append((p,event.transaction_status,child.budgets.recovery_remaining,
                              child.recovery_results))
            total=fsum(b[0] for b in parts)
            if not isclose(total,1.,abs_tol=1e-10):
                raise ArithmeticError("operation mass")
            op=SimpleNamespace(version_id=u,p_commit=pc/total,candidate=candidate,
                               spent=fsum(spend)/total,replays=count)
            captures[u]=(op,parts,total)
            return op

        super().__init__(s,c,vs,sources,template=capture,keep_success=True)
        self.continuations=[]
        self.branches=0
        index={u:i for i,u in enumerate(self.sources)}
        old=RollbackMenu(None,s,[v[0] for v in captures.values()])
        for u,(op,parts,total) in captures.items():
            i=index[u]
            # Equal menus can be merged only *after* evidence-specific pricing.
            groups=defaultdict(list)
            for p,status,remaining,evidence in parts:
                self.branches+=1
                commit=status=="committed"
                if commit:
                    child=op.candidate
                    # A nested repeat has zero expected semantic gain without
                    # intervening labels. Other second sources retain their ID.
                    usable=[v for v in sources if not cover[v]<=cover[u]]
                    probes=[SimpleNamespace(version_id=v,candidate=child,p_commit=1.)
                            for v in usable]
                    menu=RollbackMenu(None,child,probes)
                else:
                    menu=old
                rows=[]
                for v,prob,spent in menu.prices(remaining,evidence):
                    if not captures[v][0].p_commit:
                        raise ArithmeticError("unavailable first-order column")
                    # A covering commit replaces the first semantic improvement.
                    subtract=i if commit and cover[u]<cover[v] else 0
                    rows.append((index[v],subtract,prob,c.lambda_r*spent))
                if rows:
                    groups[commit,tuple(rows)].append(p/total)
            for (commit,rows),weights in groups.items():
                j,sub,pc,fee=map(np.asarray,zip(*rows))
                self.continuations.append((i,commit,fsum(weights),j,sub,pc,fee))

    def extend(self, cells, mode):
        """Rows are *observable* label cells. Never maximize in latent rows."""
        n=len(self.sources)
        flat=cells.reshape(-1,2*n+1)
        out=flat[:,:n].copy()
        delta=flat[:,n:2*n].T
        mass=flat[:,-1]
        for i,committed,p,j,sub,pc,fee in self.continuations:
            if mode!="both" and committed!=(mode=="commit"):
                continue
            values=pc[:,None]*(delta[j]-delta[sub])-fee[:,None]*mass
            out[:,i]+=p*np.maximum(0.,values.max(axis=0))
        return out.reshape(cells.shape[:-1]+(n,))


def actions(m,mode):
    """Return both full first-action vectors on the same observed history."""
    if mode not in ("commit","rollback","both"):
        raise ValueError("continuation mode")
    a=levels(m,m.n)
    n=len(m.d)
    w=m.law.mass[:,None]*m.law.delta
    direct=m.law.extend(np.r_[m.d,w.sum(0),1.],mode)
    m.pairs=m.total
    m.meta.update(states=size(a),menus=len(m.law.continuations),events=m.law.branches)
    if not a:
        return m.d,direct
    joined=copy(m)
    joined.w=np.column_stack((m.w,w))
    # The transform obtains its column count from d, including both blocks.
    joined.d=np.r_[m.d,w.sum(0)]
    t=spectrum(joined)
    prev1=prev2=None
    for k in reversed(range(len(a))):
        level=a[k]
        cells=level.h@t[level.masks]
        old=cells[:,:,:n].max(2)
        new=m.law.extend(cells,mode).max(2)
        if prev1 is not None:
            promote(m,old,cells[:,:,-1],prev1,a[k+1].edges)
            promote(m,new,cells[:,:,-1],prev2,a[k+1].edges)
        prev1,prev2=old,new
    return (np.r_[m.d,prev1.sum(1)-m.fee],
            np.r_[direct,prev2.sum(1)-m.fee])


def decide(m,mode):
    one,two=actions(m,mode)
    if np.any(one>two+1e-8):
        raise ArithmeticError("lost an R1 option")
    old=int(np.argmax(one.round(11)))
    new=int(np.argmax(two.round(11)))
    regret=float(two[new]-two[old])
    m.meta.update(r1=list(m.best(one[len(m.d):])[1:]),base=float(one[old]),
                  lift=float(two[new]-one[old]),kept=float(two[old]-one[old]),
                  regret=regret,changed=int(old!=new),strict=int(regret>1e-8))
    view=copy(m)
    view.d=two[:len(m.d)]
    return view.best(two[len(m.d):])


class Continued(Rolling):
    law_class=ContinuationLaw


ARMS={"fast":None,"all":horizon,"commit":lambda m:decide(m,"commit"),
      "rollback":lambda m:decide(m,"rollback"),"both":lambda m:decide(m,"both")}
EXTRA=("states","changed","strict")


def make(u,c,limit):
    return (Rolling if u=="all" else Continued)(c,limit,ARMS[u])


def audit(rec):
    arms=rec["arms"]
    base=arms["all"]["trace"]
    for a in arms.values():
        a["recoveries"]=sum(t["plan"][0]=="recover" for t in a["trace"])
    for u in ("commit","rollback","both"):
        arm=arms[u]
        tr=arm["trace"]
        for t in tr:
            assert abs(t["lift"]-t["kept"]-t["regret"])<1e-8
            assert min(t["regret"],t["kept"])>=-1e-8
        for t,b in zip(tr,base):
            assert t["r1"]==b["plan"] and abs(t["base"]-b["gain"])<1e-8
            assert t["spent"]==b["spent"]
            if t["plan"]!=b["plan"]:
                break
        for k in ("lift","kept","regret","changed","strict"):
            arm["root_"+k]=tr[0][k]
        arm["root_positive"]=int(tr[0]["lift"]>1e-8)
    assert arms["both"]["root_lift"]+1e-8>=max(
        arms[u]["root_lift"] for u in ("commit","rollback"))
