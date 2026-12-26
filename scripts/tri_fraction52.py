from fractions import Fraction as F
a,b=F(4,5),F(3,4)
single=(a*0,b*0)
assert sum(single)==0 and a*b==F(3,5)
print("two wrong leaves, singles and joint",*single,a*b)
