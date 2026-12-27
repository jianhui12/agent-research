"""Generate missing inputs only. All previous banks remain read-only."""
from .wide_engine import index
from .wide_bank import product,signals,call


def extend(t,r,w):
    cache=index(r["table"])
    new=[]
    def get(role,i,x):
        k=role,i,x
        if k not in cache:
            item=call(w,t,*k)
            cache[k]=item
            new.append(item)
        return cache[k]
    reach=[]
    for i,p in enumerate(t["parent"]):
        ys={r["init"][i]["value"]}
        for x in ([t["spec"][0][0]] if i==0 else sorted(reach[p],key=str)):
            a=get("a",i,x)
            y=a["value"]
            if y is None:
                continue
            ys.add(y)
            prod=product(a)
            c=t["spec"][i][2]
            if any(signals(prod,y,c)):
                y1=get("add",i,prod)["value"]
                if y1 is not None:
                    ys.add(y1)
                if y1 is None or any(signals(prod,y1,c)):
                    y2=get("add2",i,prod)["value"]
                    if y2 is not None:
                        ys.add(y2)
        reach.append(ys)
    return dict(case=t["case"],episode=t["episode"],table=new,additional=len(new),
                invalid=sum(x["invalid"] for x in new))
