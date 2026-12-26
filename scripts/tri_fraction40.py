from fractions import Fraction as F
u,l=(6,2),(F(46,10),F(32,10))
def score(rho):
    v=sum(max(a-rho,b) for a,b in zip(u,l))/2-F(3,5)
    return F(4)-rho,F(39,10),v
a,b=score(0),score(F(1,4))
assert a[0]==a[2]>a[1] and b[1]>b[2]>b[0] and a[2]>max(b)
print("upstream local verify",*a,"priced",*b)
