from fractions import Fraction as F
b=[1,0]
def loss(a):
    assert sum(a)==sum(b)
    return F(sum(i*(1-j) for i,j in zip(b,a)),2)
assert loss(b)==0 and loss(b[::-1])==F(1,2)
lo=sum(max(0,i-j) for i,j in zip(b,b[::-1]))
hi=sum(min(i,1-j) for i,j in zip(b,b[::-1]))
assert lo==hi==1
print("equal marginals, loss",loss(b),loss(b[::-1]),"conditional",F(lo,2),F(hi,2))
