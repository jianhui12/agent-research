from fractions import Fraction as F
r,s=F(3,5),F(1,4)
lb=1-r
h=1-r*s
assert lb<h<1 and 1-r*1==lb
print('all blocked vs only live paths',lb,h)
