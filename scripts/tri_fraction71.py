from fractions import Fraction as F
p=F(1,25)
assert p<F(1,20) and p*60>1>p*5
assert sum(max(y-x,0) for x,y in zip([0,5,60],[5,60,0]))==60
print('same probability, amounts',p*5,p*60,'paid 60 final 0')
