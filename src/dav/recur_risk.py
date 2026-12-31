"""独立抽签实测与反复重新开放的不重置对照。"""
import json
from multiprocessing import Pool
from random import Random
from math import sqrt
from .recur_common import Gate,fixed_risk,curve_exact

M=100000
SPECS={"tight":(48,24,(4,),0,1.),"two":(48,24,(7,7),2,1.),
       "weak":(48,24,(4,),2,.8),"curve":(48,24,(4,6),0,1.),
       "all":(384,192,(4,),0,1.)}


def once(rng,n,k,limits,b,s):
    g=Gate(n,k,len(limits))
    errors=0
    crossed=False
    while not g.closed:
        blind=g.seen<b
        audit=g.draw_int(rng.randrange(n-g.seen))
        red=audit and not blind and rng.random()<s
        errors+=g.finish(red)
        if g.flags<len(limits):
            crossed |= errors>limits[g.flags]
    return int(crossed),errors,g.used


def batch(z):
    r=Random(5513000+z)
    totals={key:[0,0,0] for key in SPECS}
    restart=[0,0,0]
    for _ in range(M//100):
        for key,spec in SPECS.items():
            v=once(r,*spec)
            for i in range(3):
                totals[key][i]+=v[i]
        v=[once(r,*SPECS["tight"])[1] for _ in range(8)]
        restart[0]+=max(v)>4
        restart[1]+=sum(v)>4
        restart[2]+=sum(v)
    return totals,restart


def probability(x,n):
    p=x/n
    a=1.95996398454
    d=1+a*a/n
    mid=(p+a*a/(2*n))/d
    radius=a*sqrt(p*(1-p)/n+a*a/(4*n*n))/d
    return [p,max(0.,mid-radius),min(1.,mid+radius)]


def run():
    with Pool(10) as pool:
        out=pool.map(batch,range(100))
    groups={}
    for key,(n,k,limits,b,s) in SPECS.items():
        count,errors,used=map(sum,zip(*(v[key] for v,_ in out)))
        theoretical=float(curve_exact(n,k,limits,b,s))
        if len(set(limits))==1:
            assert theoretical==fixed_risk(n,k,limits[0],len(limits),b,s)
        groups[key]=[theoretical,count,*probability(count,M),errors/M,used/M]
    a,b,total=map(sum,zip(*(q for _,q in out)))
    # 八窗相互独立。单窗误写恰为首红之前空票数。用其分布卷积。
    tail=[1.]+[fixed_risk(48,24,j) for j in range(5)]
    mass=[x-y for x,y in zip(tail,tail[1:])]
    d=[1.,0.,0.,0.,0.]
    for _ in range(8):
        d=[sum(mass[i]*d[j-i] for i in range(j+1)) for j in range(5)]
    return dict(trials=M,groups=groups,local=[1-(1-tail[-1])**8,a,*probability(a,M)],
                summed=[1-sum(d),b,*probability(b,M)],reset_average=total/M)


if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,separators=(",",":")))
