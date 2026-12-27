from fractions import Fraction as F
p=F(1,25)
u=1-(1-p)**2
assert p<F(1,20)<u<2*p
print('each step, at least one, union bound',p,u,2*p)
