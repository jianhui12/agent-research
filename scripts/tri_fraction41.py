from fractions import Fraction as F
u,l,v,w=4,F(39,10),F(79,20),1
assert u>v>l>u-F(w,4)
assert u-l<=F(w,4)
print("unpriced upstream, globally priced verify, constrained local",u,v,l)
