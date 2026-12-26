from fractions import Fraction as F
z,eta,cost=9,20,1
p=F(z-cost,20+eta)
assert p==F(1,5)
assert (20+eta)*p+cost==z
print("sharp with loss at the minimum failure level",p)
