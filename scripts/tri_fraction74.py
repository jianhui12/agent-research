from fractions import Fraction as F
gain=[F(3),-F(2)]
p=[F(1,4),F(3,4)]
direct=sum(x*y for x,y in zip(p,gain))
review=sum(x*max(0,y) for x,y in zip(p,gain))-F(1,4)
assert direct<0<review
print('direct vs verify then conditional recovery',direct,review)
