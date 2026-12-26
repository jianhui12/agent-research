from fractions import Fraction as F
fee=F(1,4)
fixed=max(2,3)
probe=F(max(2,3,4)+max(2,3,-4),2)-fee
local=2+F(max(0,4)+max(0,-4),2)-fee
assert fixed<probe<local
print("fixed, check single, local then check",fixed,probe,local)
