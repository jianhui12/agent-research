"""A review may select a different feasible portfolio at each label."""
import numpy as np
from .pair_v0968 import Reopen,terms,EXTRA,audit


def menus(m):
    law=m.law
    k=len(m.d)
    d=law.mask@m.d
    side=m.side@law.mask.T
    z=law.mass[:,None]*law.adjust
    x=m.f.T@z
    d[k:]+=z.sum(0)
    side[:,:,k:]+=np.stack((x,z.sum(0)-x),axis=1)
    return d,side


def report(m,i,ids):
    p=m.f[:,i]
    r=sum(terms(m.law,g,m.law.mass*f) for f,g in zip((p,1-p),ids))
    bill=m.law.c.lambda_r*np.asarray(m.law.spends)
    cost=m.fee[i]+m.b[i]@(m.law.mask[ids]@bill)-r[3]
    m.meta.update(tested=1,branch_cost=float(cost),branch_lost=float(r[0]),
                  branch_damage=float(r[1]),branches=[int(k) for k in ids])


class Review(Reopen):
    def policy(self,m):
        original=super().policy(m)
        if self.stage=="root" or self.pick or not m.n:
            return original
        d,side=menus(m)
        value=side.max(2).sum(1)-m.fee
        assert np.all(value>=m.single-1e-8)
        i=int(np.argmax(value.round(11)))
        m.meta.update(review=1,review_gain=float(max(value)-max(m.single)))
        if round(float(value[i]),11)<=float(d.round(11).max()):
            return original
        ids=side[i].round(11).argmax(1)
        report(m,i,ids)
        m.meta["changed_choice"]=int(original[1:]!=("verify",m.vs[i]))
        return float(value[i]),"verify",m.vs[i]


def make(u,c,limit):
    return Review(c,limit)


ARMS={"fast":None,"v69":Review}
