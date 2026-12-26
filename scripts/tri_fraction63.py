from fractions import Fraction as F
c,d,j,p,q=F(1,2),F(3,4),F(1,2),F(2,5),F(4,5)
fixed=1-c-d+j+(c-j)*p+(d-j)*q
assert fixed==F(9,20) and fixed+j*p==F(13,20)
print("fixed, total when success events nested",fixed,fixed+j*p)
