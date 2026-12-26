"""Independent, exhaustive, three-target check. No repository imports."""
from fractions import Fraction as F
from functools import lru_cache
def solve(p):
    ids=range(3)
    fees=(1,3,3)
    a=(F(1,10),F(1,10),p)
    def stop(e):return (sum(v*w for v,w in zip(e,(5,9,13))),1-(1-e[0])*(1-e[1])*(1-e[2]))
    def setv(e,i,z):return e[:i]+(z,)+e[i+1:]
    def pay(x,i):return x[0]+F(fees[i],10),x[1]
    def test(e,i,fn):
        x=fn(setv(e,i,1));y=fn(setv(e,i,0))
        return (F(1,10)+e[i]*x[0]+(1-e[i])*y[0],e[i]*x[1]+(1-e[i])*y[1])
    def best(items):return min(items,key=lambda x:x[0])
    def last(e,r):return best([stop(e)]+[pay(stop(setv(e,i,a[i])),i) for i in ids if fees[i]<=r])
    @lru_cache(None)
    def plan(e,v,r,review=True):
        q=[(*stop(e),'end',None)]
        for i in ids:
            if fees[i]>r:continue
            t=setv(e,i,a[i])
            choices=[last(t,r-fees[i])]
            if review and v:choices.append(test(t,i,lambda x:last(x,r-fees[i])))
            q.append((*pay(best(choices),i),'repair',i))
        if v:
            for i in ids:q.append((*test(e,i,lambda x:plan(x,0,r,review)),'verify',i))
        return best(q)
    def full(e,v,r):
        _,_,act,i=plan(e,v,r)
        if act=='end':return stop(e)
        if act=='repair':return pay(full(setv(e,i,a[i]),v,r-fees[i]),i)
        return test(e,i,lambda x:full(x,0,r))
    root=(1,1,1)
    assert plan(root,1,8,False)[2:]==('repair',1) and plan(root,1,8)[2:]==('repair',2)
    def pair(fn):return [pay(fn(setv(root,i,a[i]),1,8-fees[i]),i) for i in (1,2)]
    x,y=pair(plan); k,j=pair(full)
    g=x[0]-y[0];G=k[0]-j[0];f=j[1]-k[1]
    assert g==p*(F(49,10)-13*p)-F(1,10) and G==g-F(34,100) and f==F(81,1000)*(1-p)
    return [float(z) for z in (p,g,G,f,*k,*j)]
if __name__=="__main__":
    for i in (5,10,15,18,20,22,25,30,32,35):print(solve(F(i,100)))
