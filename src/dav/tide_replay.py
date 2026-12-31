"""独立中文修订挑战。既有订单上的判定与提取修订操作各用一次模型调用。"""
from collections import Counter
from types import SimpleNamespace
from random import Random
import sys
import json
from .tide_blind import order, WHERE, worker, IMAGE, MODEL, DIGEST

OPS=("不换","换颜色","换尺码","都换")
WORDS=(("两件东西的颜色和号都按原来来","商品保持原样"),
       ("两件对调颜色，尺寸各自照旧","号码不要动，甲的颜色给乙，乙的给甲"),
       ("两件只对调尺码，别动颜色","甲改成乙原来的尺寸，乙用甲原来的号，颜色都照旧"),
       ("两件的颜色和尺码都对调","甲乙整套互换，包括颜色和尺寸"))
N=128
MODES=("check","veto","replace","readback")


def edit(x,op,dest):
    if op not in range(4) or dest not in WHERE:
        raise ValueError("revision")
    a,b,c,d,_=x
    if op&1: a,c=c,a
    if op&2: b,d=d,b
    return a,b,c,d,dest


def case(i):
    if i not in range(N): raise ValueError("index")
    a,b,c,d,u,v=order(782000+i)
    raw=(a,b,c,d,u)
    g=i%4
    if g==0: final=(a,b,c,d,v)
    elif g==1: final=(c,b,a,d,v)
    elif g==2: final=(a,d,c,b,v)
    else: final=(c,d,a,b,v)
    # 每八例一半为错误候选。四种错误按块循环。
    bad=(i//4)%2
    mistake=(i//8)%4
    if not bad: proposal=final
    elif mistake==3: proposal=(*final[:4],u)
    else: proposal=edit(final,mistake+1,v)
    def show(x):
        return f"甲={x[0]}{x[1]}，乙={x[2]}{x[3]}，送{x[4]}"
    text=(f"原单：{show(raw)}。\n用户第一次修订：{WORDS[g][(i//32)%2]}。"
          f"\n用户最后修订：别再送{u}，送到{v}。我同意这两次修改。")
    audit=("核对待写订单是否逐项符合用户最后的要求，注意两件商品不能弄反。"
           "完全一致返回 PASS，有任何冲突返回 FAIL。只输出 verdict 字段。\n"
           +text+"\n待写订单，"+show(proposal)+"。")
    extract=("从两次修改提取相对于原单的最终操作和最终配送地。"
             "只换尺寸选换尺码，两项都调换选都换。\n"+text)
    return raw,proposal,final,audit,extract


def extract_once(w,text,seed):
    fmt=dict(type="object",properties={"商品":dict(type="string",enum=list(OPS)),
             "配送":dict(type="string",enum=list(WHERE))},required=["商品","配送"],additionalProperties=False)
    req=dict(model=MODEL,stream=False,think=False,keep_alive="5m",format=fmt,
             messages=[dict(role="user",content=text)],
             options=dict(temperature=0.,seed=seed,num_predict=48,num_ctx=1024))
    raw=w.api("/api/chat",req)
    try:
        val=json.loads(raw["message"]["content"])
        return [OPS.index(val["商品"]),val["配送"]] if val["配送"] in WHERE else None
    except (ValueError,KeyError,TypeError):
        return None


def authorize(mode,proposal,parsed,verdict,confirm):
    # 每个策略独立模拟。两次修改前的许可不能使用，审核和写入各有独立事件。
    if mode not in MODES:
        raise ValueError("mode")
    if mode=="check" and verdict!="pass": return None
    if mode!="check" and parsed is None: return None
    if mode=="veto" and parsed!=proposal: return None
    goods=proposal if mode in ("check","veto") else parsed
    version=2+int(goods!=proposal)
    if mode=="readback" and not confirm(goods): return None
    return version,goods


def commit(permit,version,goods):
    if not permit or permit.pop(0)!=(version,goods):
        return None
    return ("receipt",goods)


def renew(decision, accept):
    """两次修订使此前同意失效。返回值仅可消费一次。"""
    if decision is None:
        return []
    version,goods=decision
    return [(version,goods)] if accept(version,goods) else []


def score(rows):
    if sorted(r[0] for r in rows)!=list(range(N)): raise ValueError("sample")
    out={k:Counter() for k in MODES}
    for i,v,op in rows:
        raw,p,truth,_,_=case(i)
        parsed=edit(raw,*op) if op is not None else None
        for mode,s in out.items():
            decision=authorize(mode,p,parsed,v,lambda x:x==truth)
            if decision is None:
                s["reject"]+=1
                continue
            grant=renew(decision,lambda version,goods: version in (2,3))
            result=commit(grant,*decision)
            assert result is not None and result[0]=="receipt"
            success=result[1]==truth
            s["ok" if success else "wrong"]+=1
            s["repaired"]+=int(success and p!=truth)
            s["spoiled"]+=int(not success and p==truth)
            s["updated"]+=int(decision[0]==3)
    return {k:{f:s[f] for f in ("ok","wrong","reject","repaired","spoiled","updated")}
            for k,s in out.items()}


def run(device):
    jobs=list(range(N))
    Random(78199).shuffle(jobs)
    meta={}
    a=SimpleNamespace(gpu=device,volume="ollama",image=IMAGE,digest=DIGEST[MODEL])
    rows=[]
    with worker(a,meta) as w:
        for i in jobs:
            _,_,_,text,parser=case(i)
            verdict=w.infer(text,True,812000+i)["value"]
            op=extract_once(w,parser,812000+i)
            rows.append([i,verdict,op])
    return dict(model=MODEL,digest=meta["digest"],image=IMAGE,ollama=meta["ollama"],
                device=device,gpu_bytes=meta["gpu_bytes"],rows=rows,summary=score(rows))


if __name__=="__main__":
    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv)>1 else 0),
                     sort_keys=True,separators=(",",":")))
