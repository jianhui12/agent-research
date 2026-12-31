"""冻结正式分组。按用户而非判决独立配对比较。"""
import json
from math import comb
from random import Random
from .crest_live import run,keys,scenario,decisions,ARMS


def contrast(a,b):
    u=sum(x==1 and y!=1 for x,y in zip(a,b,strict=True))
    v=sum(x!=1 and y==1 for x,y in zip(a,b,strict=True))
    m=u+v
    p=min(1.,2*sum(comb(m,k) for k in range(min(u,v)+1))/2**m)
    rng=Random(115370)
    d=[int(x==1)-int(y==1) for x,y in zip(a,b)]
    stats=sorted(sum(rng.choices(d,k=len(a))) for _ in range(10000))
    return [u,v,p]+[round(100*t/len(a),4) for t in (sum(d),stats[250],stats[9750])]


def score(d):
    ids=keys(d["part"])
    assert len(ids)==168 and not set(ids).intersection(keys("dev"))
    out={}
    for model,z in d["results"].items():
        rows=z["rows"]
        assert [r[0] for r in rows]==ids
        # 仅编号与字段位影响会话状态。这里不调用数据库或模型。
        choices={}
        for m in ARMS:
            v=[(-1 if code<0 else int(code==truth)) for _,truth,code,*_ in
               decisions(m,rows,[[None]]*178)]
            assert [v.count(c) for c in (1,0,-1)]==z["out"][m][:3]
            choices[m]=v
        part=[]
        for k in range(3):
            n=bad=seen=easy=inv=0
            for j in range(56*k,56*k+56):
                i,q,u,b,y,c,x=rows[j]
                truth=scenario(None,i,j,168)[3]
                if b<0 or y<0 or c<0:
                    inv+=1
                    continue
                n+=1
                bad+=int(b!=truth)
                seen+=int(b!=truth and y)
                easy+=c
            part.append([n,bad,seen,easy,inv])
        pairs={m+"/"+b:contrast(choices[m],choices[b]) for m,b in
               (("adaptive","fixed"),("adaptive","direct"),("always","direct"),
                ("bound","direct"),("bound","always"))}
        out[model]=dict(pairs=pairs,phases=part,
            phase_ok={m:[choices[m][i:i+56].count(1) for i in (0,56,112)] for m in ARMS})
    return out


if __name__=="__main__":
    d=run("test",0)
    d["score"]=score(d)
    print(json.dumps(d,sort_keys=True,separators=(",",":")))
