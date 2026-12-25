import numpy as np
from .pair_moments import single


def menus(m):
    i,j=np.where(np.triu(m.allowed,1))
    if not len(i):
        return (m.v1,)*3
    ff=m.moment(i,j)
    left=m.after(i,j,ff)
    right=m.after(j,i,ff)
    u=np.r_[i,j]
    x=np.concatenate((left,right))
    full=m.branch.copy()
    np.maximum.at(full,u,x)
    fixed=m.single.copy()
    optional=m.single.copy()
    np.maximum.at(fixed,u,x.sum(1)-m.fee[u])
    np.maximum.at(optional,u,np.maximum(x,m.branch[u]).sum(1)-m.fee[u])
    a,b,c=m.best(fixed),m.best(optional),m.best(full.sum(1)-m.fee)
    assert m.v1[0]<=a[0]+1e-9 and a[0]<=b[0]+1e-9 and b[0]<=c[0]+1e-9
    gross=m.branch.sum(1)
    interaction=left.sum(1)+m.fee[j]+m.d.max()-gross[i]-gross[j]
    m.meta.update(positive=int((interaction>1e-8).sum()),negative=int((interaction< -1e-8).sum()),
                  extra=a[0]-m.v1[0],cancel=b[0]-a[0],switch=c[0]-b[0])
    return a,b,c


def audit(r):
    x=r['arms']
    for u in ('fixed','option','adapt'):
        a=x[u]
        root=a['trace'][0]
        for k in EXTRA[:5]:
            a['root_'+k]=root.get(k,0)
        a['root_switches']=int(root.get('switch',0)>1e-8)
    assert all(x['adapt']['root_'+k]==x['fixed']['root_'+k] for k in EXTRA[:5])


EXTRA=('positive','negative','extra','cancel','switch')
ARMS={'fast':None,'one':single,'fixed':lambda m:menus(m)[0],
      'option':lambda m:menus(m)[1],'adapt':lambda m:menus(m)[2]}
