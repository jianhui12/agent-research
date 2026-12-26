from fractions import Fraction as F
a,b=(0,40),(20,20)
assert sum(a)==sum(b)
p,q=[F(x.count(0),2) for x in (a,b)]
assert 20*p>20*q
print("same mean",sum(a)//2,"success",p,q)
