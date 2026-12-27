from fractions import Fraction as F
p=F(1,10)
u=p*5-(1-p)
no_info=max(0,u)
rare_info=5*p
assert rare_info>no_info
print('fair coin vs revealing rare positive',no_info,rare_info)
