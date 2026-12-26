"""Rational switch examples. One root, two faithful copies, final loss 20."""
from fractions import Fraction as F

def pair(p,ok):
    # Root failure spends one unit, commit spends three, one signal costs 1/4.
    alarm=F(1,10)+F(4,5)*p
    fee=(1+2*ok)/4
    direct=(1-ok)*p
    test=(1-F(9,10)*ok)*p
    jr=20*direct+fee
    jv=20*test+F(1,4)+alarm*fee
    return jr-jv,direct-test,(1-ok)*(1-alarm)

def verify():
    examples=[(F(1,10),F(4,5)),(F(1,4),F(4,5)),(F(1,4),F(1))]
    expected=[('0.123','-0.008','0.164'),('-0.195','-0.02','0.14'),('-0.225','-0.025','0')]
    for (p,ok),values in zip(examples,expected):
        d=pair(p,ok)
        assert d==tuple(map(F,values))
        for t in range(21):
            assert (20-t)*d[1]<=0
        print(p,ok,*d)
    assert pair(F(67,424),F(4,5))[0]==0
    print("crossing=67/424")

if __name__=="__main__":
    verify()
