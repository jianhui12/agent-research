from fractions import Fraction as F
p,h,r=F(6,10),F(54,100),F(4,100)
assert p-h-r<F(1,20)<p-h
print("cannot decide",p-h-r,p-h)
