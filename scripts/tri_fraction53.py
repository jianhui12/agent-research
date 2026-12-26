from fractions import Fraction as F
gain,harm=F(8,100),F(18,100)
assert gain>0>gain-harm and gain-harm==F(8,10)-F(9,10)
print("one-sided, symmetric",gain,gain-harm)
