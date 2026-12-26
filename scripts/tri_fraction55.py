from fractions import Fraction as F
b=F(1,4)
d=[F(3,20),F(3,20)]
assert all(x<b for x in d) and sum(d)>b
print("separate vs cumulative",sum(d),b-d[0])
