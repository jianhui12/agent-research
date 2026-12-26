def gap(a,b):
    return sum(max(x)-y for x,y in zip(a,b))
forced=[4,1]
assert gap([[4,3],[1,0]],forced)==0
assert gap([[4,3],[1,2]],forced)==1
print("exchangeable and nonexchangeable gaps",0,1)
