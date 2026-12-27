from fractions import Fraction as F
# two local transactions each worth 1 on fail, harmful otherwise
p=F(1,2)
fee=F(3,4)
assert p-fee<0<p*2-fee
print('verify then single or group',p-fee,2*p-fee)
