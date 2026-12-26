from fractions import Fraction as F
r=F(4,5)
p,q=r*F(1,2),r*F(3,4)
u=p*(1-q/r)
assert u==F(1,10)<p*(1-q)<min(p,1-q)
print("conditional upper, product upper, marginal",u,p*(1-q),min(p,1-q))
