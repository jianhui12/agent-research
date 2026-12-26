from fractions import Fraction as F
u,d=F(4,5),F(1,20)
a=min(1,d/u)
assert a*u==d and u>d and (1-(1-a)**2)*u>d
print("once",a,a*u,"twice",(1-(1-a)**2)*u)
