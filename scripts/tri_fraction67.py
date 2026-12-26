from fractions import Fraction as F
from itertools import product
mass={(a,b,c):F(int(a==c),4) for a,b,c in product(range(2),repeat=3)}
marginal={(a,c):sum(mass[a,b,c] for b in (0,1)) for a,c in product(range(2),repeat=2)}
assert marginal[0,0]==F(1,2)!=F(1,4)
print('project middle axis jointly not independent',marginal[0,0],F(1,4))
