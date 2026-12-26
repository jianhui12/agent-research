from fractions import Fraction as F
p=F(1,2)
r=F(2,3)
vec=1-p+p*(1-r)**2
ind=(1-p*r)**2
assert vec==F(5,9) and ind==F(4,9)
print('shared old parent vs independent copies',vec,ind)
