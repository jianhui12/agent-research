from fractions import Fraction as F
# Paired hidden worlds; a public signal enables a later correction.
worlds=[(F(1,4),[0,20,0]),(F(1,4),[0,0,5]),(F(1,2),[5,10,60])]
d=[sum(p*int(z[0]==0)*(z[i+1]-z[i]) for p,z in worlds) for i in range(2)]
end=sum(p*int(z[0]==0)*z[-1] for p,z in worlds)
assert sum(d)==end==F(5,4) and d[1]<0
print('anchored drifts vs endpoint',d,end)
