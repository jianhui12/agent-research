from fractions import Fraction as F
b,a=F(3,5),F(4,5)
old=min(b,1-a)
new=b-min(a,b)
assert old==F(1,5) and new==0
print("nested perfect replacements",old,new)
