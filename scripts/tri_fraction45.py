from fractions import Fraction as F
old=[0,20]
def h(new):
    return F(sum(max(0,b-a) for a,b in zip(old,new)),2)
assert sum(old)==sum(old[::-1]) and h(old)==0 and h(old[::-1])==10
print("same marginal mean, positive parts",h(old),h(old[::-1]))
