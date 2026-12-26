from fractions import Fraction as F
q=F(1,10)
damage=F(1,5)
assert q>0 and q-damage<0
print("ordinary, adverse priced, restored",q,q-damage,q)
