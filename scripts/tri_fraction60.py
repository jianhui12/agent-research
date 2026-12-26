from fractions import Fraction as F
p,q=F(1,100),F(99,100)
assert 1-q<F(1,20)<1-p
print("remaining FIFO vs best",1-p,1-q)
