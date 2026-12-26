from fractions import Fraction as F
q=[4,3,1]
r=[5,1,0]
g=max(q)
eligible=[i for i in range(3) if q[i]>=F(g,2)]
k=min(eligible,key=lambda i:r[i])
assert k==1 and r[k]<=r[0] and g-q[k]<=F(g,2)
print("raw, retained, risk before and after",g,q[k],r[0],r[k])
