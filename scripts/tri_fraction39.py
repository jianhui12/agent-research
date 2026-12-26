from fractions import Fraction as F
a,b=(3,3,4),(-1,-1,-1)
fee=F(1,4)
def best(x,allow):
    return max(0,*x,sum(x[:2]) if allow else 0)
d=best([i+j for i,j in zip(a,b)],True)
v=[best(a,k)+best(b,k)-fee for k in (False,True)]
assert v[0]<d<v[1]
print("restricted, direct, full",v[0],d,v[1])
