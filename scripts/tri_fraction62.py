from fractions import Fraction as F
p,d=F(7,10),F(1,20)
done=[F(1,4),F(13,20),F(17,25)]
ok=[p-x<=d for x in done]
assert ok==[False,True,True]
print("monotone admission",ok)
