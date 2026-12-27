from fractions import Fraction as F
rows=[(0,0,0),(9,F(1,10),F(1,2)),(3,F(1,25),F(4,5))]
best=max(g for g,p,d in rows if p<=F(1,20) and d<=1)
assert best==3
print('decline vs feasible rescue',0,best)
