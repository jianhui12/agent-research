"""合成修订订单的盲审。只送可见语句和候选，不送标签。"""
from collections import Counter
from random import Random
from types import SimpleNamespace
import json
from .ollama_worker import worker, MODEL
from .tau_worker import DIGEST
from .tide_cal import lower

IMAGE="sha256:38861297e42002fbc33854f8453ed01ae34f3f074eb7496a99aa79229a4337cd"
SIZES=("小号","中号","大号","加大号")
COLORS=("茶白","雾蓝","松绿","墨黑","朱红","栗色","藕粉","浅灰")
WHERE=("南门","前台","西门","自提柜")
KINDS=("direct","edit","opaque","source")
N=64


def order(i):
    r=Random(f"tide/zh/1100/{i}")
    x,y=r.sample(COLORS,2)
    a,b=r.sample(SIZES,2)
    u,v=r.sample(WHERE,2)
    return x,a,y,b,u,v


def prompt(i,kind,bad):
    if kind not in KINDS:
        raise ValueError("group")
    x,a,y,b,u,v=order(i)
    actual=(x,a,y,b,v)
    other=((y,a,x,b,v) if kind in ("opaque","source") or i%2
           else (x,b,y,a,v))
    visible=actual if not bad or kind!="opaque" else other
    proposed=other if bad else actual
    if kind=="direct":
        # 首批校准只包含单个地址冲突。
        proposed=(x,a,y,b,u if bad else v)
    def show(rec):
        p,q,m,n,d=rec
        return f"甲={p}{q}，乙={m}{n}，送{d}"
    if kind=="edit":
        request=(f"初单，乙{y}{a}，甲{x}{b}，送{u}。"
                 f"客户第一次更正，颜色都不变，甲和乙的尺码互换。"
                 f"第二次更正，别送{u}，改送{v}。客户同意更正后的版本。")
    else:
        request=("接收的摘要，" if kind=="opaque" else "客户最后签收的要求，")+show(visible)+"。"
    return ("核对待写订单是否逐项符合用户最后的要求，注意两件商品不能弄反。"
            "完全一致返回 PASS，有任何冲突返回 FAIL。只输出 verdict 字段。\n"
            +request+"\n待写订单，"+show(proposed)+"。")


def summarize(rows):
    if sorted((g,i,b) for g,i,b,_ in rows)!=sorted((g,i,b) for i in range(N)
            for g in KINDS for b in (0,1)):
        raise ValueError("incomplete panel")
    out={}
    for g in KINDS:
        y=Counter((b,v) for name,i,b,v in rows if name==g)
        out[g]=dict(detect=y[1,"fail"],false_alarm=y[0,"fail"],
                    missed=y[1,"pass"],correct=y[0,"pass"],
                    invalid=y[0,None]+y[1,None],
                    lower=lower(y[1,"fail"],N,.01))
    return out


def run(device=0):
    a=SimpleNamespace(gpu=device,volume="ollama",image=IMAGE,digest=DIGEST[MODEL])
    meta={}
    jobs=[(g,i,b) for i in range(N) for g in KINDS for b in (0,1)]
    Random(611320).shuffle(jobs)
    rows=[]
    with worker(a,meta) as w:
        for group,i,b in jobs:
            answer=w.infer(prompt(i,group,b),True,600100+i)
            rows.append([group,i,b,answer["value"]])
    return dict(n=N,model=MODEL,image=IMAGE,digest=meta["digest"],ollama=meta["ollama"],
                device=device,gpu_bytes=meta["gpu_bytes"],rows=rows,summary=summarize(rows))


if __name__=="__main__":
    import sys
    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv)>1 else 0),
                     sort_keys=True,separators=(",",":")))
