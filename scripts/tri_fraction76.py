from fractions import Fraction as F
q=F(1,10)
b=F(1,20)
a=[(0,0),(10,F(2,5))]
c=[(0,0),(1,F(1,50)),(F(9,10),F(1,100))]
best=max(q*v+(1-q)*u for v,x in a for u,y in c if q*x+(1-q)*y<=b)
assert q*a[1][1]+(1-q)*c[1][1]>b
assert best==F(181,100)>1-q
print('joint attainable vs equal budget',best,1-q)
