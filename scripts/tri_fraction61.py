from fractions import Fraction as F
w=[F(9,10),F(1,10)]
posterior=[F(1,100),1]
u=[x*y for x,y in zip(w,posterior)]
assert w[0]>w[1] and u[0]<u[1]
print("order reversal",*u)
