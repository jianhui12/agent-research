from fractions import Fraction as F
b=F(1,20)
q=F(1,10)
need=F(2,5)
other=b-(need-b)*q/(1-q)
assert other>=0 and q*need+(1-q)*other==b
assert (-F(1,10)+F(1,5))/2==b and F(1,5)/2>b
print('fair transfer',need,other,'do not allocate negative reserves')
