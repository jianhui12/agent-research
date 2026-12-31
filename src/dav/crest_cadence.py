"""出现一次错误后，固定可投入核查次数和观察窗口。"""

PRE=("surge","spread","private","quiet","narrow","short")
POST=PRE+("instant",)


def front(k=20,length=384,maximum=92):
    if k<1 or maximum<1 or not k<=length<=k*maximum:
        raise ValueError("infeasible window")
    values=[]
    for rest in reversed(range(k)):
        m=max(1,length-maximum*rest)
        values.append(m)
        length-=m
    return values


def schedule(arm):
    if arm not in POST: raise ValueError("unknown")
    if arm=="spread": return [19]*16+[20]*4
    return front(maximum=64 if arm=="narrow" else 92)


def expected(plan,p):
    return sum(m*(1-p)**j for j,m in enumerate(plan))


if __name__=="__main__":
    from .crest_run import batch,emit
    scenes=("stable","slow","restart","mismatch","blind","late","return")
    emit(batch(scenes,("fixed","target","mix","serial")+POST,
               {s:list(range(682000+100*i,682008+100*i)) for i,s in enumerate(scenes)}))
