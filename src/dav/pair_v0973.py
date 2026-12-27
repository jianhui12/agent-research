"""Only when the proposed continuation exceeds its budget, try another source."""
import numpy as np
from .pair_v0968 import ledger
from .pair_v0970 import fits
from .pair_v0972 import Anchored,drift,audit,EXTRA,suffix_stats


def available(g,drifts,left):
    g=np.asarray(g)
    ok=np.all(np.asarray(drifts)<=np.asarray(left)+1e-10,axis=1)
    assert ok[0] and abs(g[0])<1e-9
    i=int(np.argmax(np.where(ok,g,-np.inf).round(11)))
    return float(g[i]),i


def utility(law):
    return law.change-law.c.lambda_r*np.asarray(law.spends)


class Redirect(Anchored):
    def alternatives(self):
        law=self.current.law
        d=[drift(law,self.w,i) for i in range(len(law.sources))]
        g,j=available(law.mass@utility(law),d,np.subtract(self.caps,self.paid))
        return g,j,d[j]

    def decline(self,a,t):
        g,j,inc=self.alternatives()
        if not j:
            return super().decline(a,t)
        m=self.current
        law=m.law
        assert all(fits(self.paid,inc,self.caps))
        v=law.sources[j]
        self.pending=m.s.graph.versions[v].node_id,v
        a.version_id=v
        a.reason="feasible alternative after budget rejection"
        self.paid=tuple(x+y for x,y in zip(self.paid,inc))
        t["lost"],t["severity"],t["saved"],t["decrease"],t["rise"]=ledger(law,j)
        wide=int(len(law.cover[j])>=3)
        t.update(proposed=t["plan"],plan=["recover",v],proposed_gain=t["gain"],
                 gain=g,moved=1,pay_p=inc[0],pay_d=inc[1],multi=0,local=1-wide,
                 upstream=wide,exposure=float(law.wide[j]))
        return a


def make(u,c,limit):
    return Redirect(c,limit)


ARMS={"fast":None,"v73":Redirect}
