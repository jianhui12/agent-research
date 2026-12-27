from fractions import Fraction as F
for losses in ([0,1,0],[0,1,60]):
    local=sum(x==0 and y>0 for x,y in zip(losses,losses[1:]))
    rescues=sum(x>0 and y==0 for x,y in zip(losses,losses[1:]))
    assert local-rescues==int(losses[-1]>0)
    assert local>=int(losses[-1]>0)
    print('losses, local, final',losses,local,losses[-1])
assert F(1,25)*60>F(1,10)*5
