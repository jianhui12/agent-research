"""Rational two-output counterexample. A reduced action table, not a DAG fitting exercise."""
from fractions import Fraction as F

def scores(p,s,allow=True):
    # Error bit shared by both targets. A root failure costs one, commit costs three.
    # Each local attempt costs one and replaces only its own output on success.
    def best(q,m):
        loc=10*s*q-m/4
        up=16*q-13*m/20
        return max(F(0),loc,up,2*loc if allow else F(0))
    z=(1+8*p)/10
    check=best(9*p/10,z)+best(p/10,1-z)-F(1,4)
    return [check,16*p-F(13,20),(2 if allow else 1)*(10*s*p-F(1,4)),F(0)]

def verify():
    for p,s,winner in [(F(3,100),F(1),0),(F(3,10),F(3,5),1),(F(3,10),F(1),2)]:
        v=scores(p,s)
        assert v.index(max(v))==winner and v.count(v[winner])==1
        print(p,s,*v)
    x=scores(F(3,10),F(1),False)
    assert x[1]==max(x)
    print("single",*x)
if __name__=="__main__":
    verify()
