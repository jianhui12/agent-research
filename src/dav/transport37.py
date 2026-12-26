"""Conditional replay kernels, private to a single timing comparison."""
import numpy as np
from .pair_moments import joint
from .pair_v0935 import MaskLaw
from .exact_belief import ExactLimitExceeded

def current(s):
    return tuple(sorted(n.current_version_id for n in s.graph.logical_nodes.values()))

def project(ids,mass,keep):
    keep=tuple(sorted(keep))
    drop=tuple(i for i,x in enumerate(ids) if x not in keep)
    kept=tuple(x for x in ids if x in keep)
    if set(kept)!=set(keep):
        raise ArithmeticError("projection outside joint")
    return keep,mass.sum(axis=drop).transpose(tuple(kept.index(x) for x in keep))

class Kernels:
    """Fresh CPTs are independent of old labels given all live parents.

    Charge a real VE for each new conditional table. Never share prices,
    replay evidence, observations or choices across hypothetical states.
    """
    def __init__(self):
        self.cache={}
        self.hits=0
        self.width=0

    def extend(self,t,old,mass):
        live=current(t)
        new=tuple(v for v in live if v not in old)
        if not new:
            return old,mass.reshape((2,)*len(old))
        ids=old+new
        if len(ids)>16:
            raise ExactLimitExceeded("transport width")
        self.width=max(self.width,len(ids))
        g=t.graph
        # Parent indices in the same old+fresh ordering, irrespective of version ids.
        key=(len(old),tuple((g.versions[v].intrinsic_error_prob,
                   tuple(sorted((ids.index(u),g.graph.edges[u,v]["propagation_prob"])
                                for u in g.graph.predecessors(v)))) for v in new))
        if key not in self.cache:
            axes,q=joint(t,{},set(ids))
            table=q.transpose(tuple(axes.index(v) for v in ids)).reshape(mass.size,-1)
            norm=table.sum(axis=1,keepdims=True)
            if not np.all(norm>1e-250):
                raise ExactLimitExceeded("conditional support")
            self.cache[key]=table/norm
        else:
            self.hits+=1
        return ids,(mass.reshape(-1,1)*self.cache[key]).reshape((2,)*len(ids))

class TransportLaw(MaskLaw):
    def __init__(self,s,c,vs,src,parent,kernels):
        self.kernels=kernels
        self.before=current(s)
        ids,q=kernels.extend(s,parent.axes,parent.mass)
        _,self.posterior=project(ids,q,self.before)
        if abs(float(self.posterior.sum())-1)>1e-8:
            raise ArithmeticError("posterior mass")
        super().__init__(s,c,vs,src)
        self.width=max(self.width,kernels.width)

    def _joint_provider(self,t,observations,keep):
        # This provider runs only inside the constructor. Later labels are
        # integrated by Law.observe on each branch's own posterior.
        ids,q=self.kernels.extend(t,self.before,self.posterior)
        return project(ids,q,keep)
