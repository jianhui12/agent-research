from fractions import Fraction as F
budget=2
current=(1,1,1)
assert current[0]<=budget<sum(current)
assert -F(1,4)*sum(current[:budget])<0
live=(1,1)
assert sum(live)<=budget<sum(live+(1,))
print("current-only full fees",sum(current),sum(live),"budget",budget)
