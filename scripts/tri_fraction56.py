from fractions import Fraction as F
d=F(1,20)
p=[F(1,3),F(1,4)]
u=[F(1,25),F(1,20)]
bound=sum(x*y for x,y in zip(p,u))
assert bound<=d and 1-(1-d)**2>d
print("disjoint first divergence",bound,"repeated independent risks",1-(1-d)**2)
