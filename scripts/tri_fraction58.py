from fractions import Fraction as F
p=F(4,5)
assert p-p*p==F(4,25) and p-p==0
assert p*F(1,2)-p*F(1,2)*F(3,4)==F(1,10)
print("independent versus shared",p-p*p,p-p,"extra private keys",F(1,10))
