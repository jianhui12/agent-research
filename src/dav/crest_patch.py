"""保留初版的未修改位置，只让新许可覆盖新提案。"""
import json
from pathlib import Path
import sys
from .crest_live import Lease,Allocation,scenario,keys,ARMS
from .crest_orders import apply,build,read
from .crest_confirm import contrast

MODES=("source","required","random","alarm","relay")
FILES=Path(__file__).resolve().parents[2]/"docs"/"crest"


def combine(base,field,answer):
    if base not in range(4) or answer not in (0,1) or field not in (0,1):
        raise ValueError("code")
    return (base & ~(1<<field)) | (answer<<field)


def arm(rows,mode,users,execute):
    if mode not in MODES: raise ValueError("arm")
    a=Allocation({"random":"fixed","alarm":"adaptive","relay":"direct"}.get(mode,"always"),len(rows))
    res=[]
    asked=lost=changed=rescued=0
    for j,(i,q,draft,code,y,c,fix) in enumerate(rows):
        t=users[i][0]
        _,missing,field,goal,shown=scenario(t,i,j,len(rows))
        book=Lease()
        book.approve(draft,True)
        book.change()
        ask=a.ask(j)
        if min(code,draft)<0:
            res.append(-1)
            continue
        if ask:
            asked+=1
            # 与 v113 相同，只提供转述后模型提案是否错的位。
            a.feedback(j,code!=goal,y,c)
        if mode=="required" and q!=missing and missing!=field:
            res.append(-1)
            continue
        reply=((goal if ask else shown)>>field)&1
        patch=combine(draft,field,reply)
        book.approve(patch,True)
        if not book.consume(patch) or book.consume(patch):
            raise ValueError("permit")
        ok=execute(t,patch,goal)
        assert ok==int(patch==goal)
        changed+=int(draft!=patch)
        rescued+=int(code!=goal and ok)
        lost+=int(code==goal and not ok)
        res.append(ok)
    return res,[res.count(1),res.count(0),res.count(-1),asked,changed,rescued,lost,a.at or 0]


def evaluate(d,box,users):
    def real(t,p,g):
        return int(apply(box,t,p)==apply(box,t,g))
    out={}
    for model,v in d["results"].items():
        rows=v["rows"]
        assert [x[0] for x in rows]==keys(d["part"])
        obs={}
        outcomes={}
        for m in MODES:
            outcomes[m],obs[m]=arm(rows,m,users,real)
        for k in ("bound","always","direct"):
            ref=[]
            for j,(i,q,draft,z,y,c,fix) in enumerate(rows):
                _,_,pos,g,_=scenario(users[i][0],i,j,len(rows))
                if k=="bound" and z>=0: z=combine(z,pos,g>>pos&1)
                if k=="always": z=fix
                ref.append(-1 if z<0 else int(z==g))
            outcomes[k]=ref
            assert [ref.count(x) for x in (1,0,-1)]==v["out"][k][:3]
        diffs={a+"/"+b:contrast(outcomes[a],outcomes[b]) for a,b in
               (("source","bound"),("source","always"),("source","direct"),
                ("required","source"),("alarm","random"),("relay","direct"))}
        out[model]=dict(modes=obs,diffs=diffs)
    return out


if __name__=="__main__":
    box,db=read()
    file="test114" if "--test" in sys.argv else "dev113"
    d=json.loads((FILES/(file+".json")).read_text())
    print(json.dumps(evaluate(d,box,build(db)),sort_keys=True,separators=(",",":")))
