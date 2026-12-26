from fractions import Fraction as F
r=F(1,2)
actual=r*(1-(1-r)**2)
bound=1-(1-r*r)**2
assert actual<bound and 1-r < 1-r*bound < 1-r*actual
print('shared suffix true vs path upper, improved floor',actual,bound,1-r*bound)
