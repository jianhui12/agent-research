"""A nonnegative label-contingent reserve, balanced before observing the label."""
import numpy as np
from .pair_v0968 import audit as common_audit
from .pair_v0974 import Retest,branches,suffix_stats,EXTRA


def allocate(q,b,r):
    need=np.maximum(0.,r)
    assert np.allclose(q.sum(),1.) and np.all(q>=0.)
    delta=np.zeros((2,2))
    if q.min()<=1e-12 or np.any(q@need>b+1e-12):
        return delta
    for k in range(2):
        j=int(np.argmax(need[:,k]))
        gap=need[j,k]-b[k]
        if gap>1e-10:
            delta[j,k]=-gap
            delta[1-j,k]=gap*q[j]/q[1-j]
    if np.any(b-delta<need-1e-9):
        return np.zeros((2,2))
    assert np.allclose(q@delta,0.,atol=1e-10,rtol=0.)
    return delta


def greedy(q,g,r,b):
    return g.round(11).argmax(1)


class Allocate(Retest):
    pending_transfer=None
    assignment=staticmethod(greedy)

    def decide(self,s):
        tr=np.zeros(2)
        if self.pending_transfer is not None:
            v,delta=self.pending_transfer
            assert v==self.previous
            tr=delta[("fail","pass").index(s.observations[v])]
            self.paid=tuple(self.paid+tr)
            self.pending_transfer=None
            assert np.all(np.asarray(self.paid)<=np.asarray(self.caps)+1e-9)
        a=super().decide(s)
        t=self.log[-1]
        t.update(transfer_p=float(tr[0]),transfer_d=float(tr[1]))
        if self.stage!="root" and a.action_kind=="verify":
            m=self.current
            w=self.w if t.get("review") else self.weights(t)
            i=m.vs.index(a.version_id)
            q,g,r=branches(m,w,i)
            b=np.subtract(self.caps,self.paid)
            ids=self.assignment(q,g,r,b)
            delta=allocate(q,b,r[np.arange(2),ids])
            self.pending_transfer=(a.version_id,delta)
            t.update(allowance=int(np.any(delta)),label_p=q.tolist(),
                     reserve=(b-delta).tolist(),forecast=ids.tolist())
        return a


def audit(r):
    common_audit(r)
    for name,a in r["arms"].items():
        if name=="fast":
            continue
        paid=np.zeros(2)
        for t in a["trace"]:
            paid+=[t.get("pay_p",0.)+t["transfer_p"],t.get("pay_d",0.)+t["transfer_d"]]
            assert np.all(paid<=np.array(Allocate.caps)+1e-8)
            if "reserve" in t:
                b=Allocate.caps-paid
                assert np.min(t["reserve"])>=-1e-8
                assert np.allclose(np.asarray(t["label_p"])@t["reserve"],b,atol=1e-8,rtol=0.)


EXTRA=EXTRA+("allowance","transfer_p","transfer_d")


def make(u,c,limit):
    return Allocate(c,limit)


ARMS={"fast":None,"v75":Allocate}
