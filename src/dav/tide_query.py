"""两次编码、一次真实字段答复，按当前版本重新申请许可。"""
from random import Random
from collections import Counter
from types import SimpleNamespace
import json
import sys
from .tide_replay import edit,commit,renew
from .tide_blind import order,worker,IMAGE,MODEL,DIGEST
from .tau_worker import infer

N=96
WORDS=(("甲乙都按最初的配色和尺码，不用改货。","两件都照原单，只改收货地点。","东西原样，颜色和大小都别变。"),
       ("两个颜色掉个个儿，尺码留在原来的商品上。","尺码不动，把甲乙的颜色互换。","甲用乙的色，乙用甲的色，各自大小保持。"),
       ("保留甲乙原有配色，把尺码对调。","换的是号数，两件用对方的大小，别动颜色。","让甲用乙的尺码，乙用甲的，两款颜色照旧。"),
       ("颜色和号数全部对调。","甲选乙原来的颜色及尺寸，乙反过来一样办。","这两份商品整体互换，大小颜色全跟着换。"))
DESC=("颜色照旧、尺码照旧","互换颜色、尺码照旧","颜色照旧、互换尺码","互换颜色、互换尺码")
MODES=("one","color","size","dispute","stop","full")


def case(i):
    a,b,c,d,u,v=order(928000+i)
    base=(a,b,c,d,u)
    op=i%4
    sentence=WORDS[op][i//32]
    if op==0: truth=(a,b,c,d,v)
    elif op==1: truth=(c,b,a,d,v)
    elif op==2: truth=(a,d,c,b,v)
    else: truth=(c,d,a,b,v)
    text=f"原单：甲{a}{b}，乙{c}{d}。客户说：{sentence} 另已在收货栏把{u}改成{v}。"
    return base,v,truth,text


def packet(i,j):
    r=Random(f"tide106/{i}")
    codes=list(range(4))
    r.shuffle(codes)
    if j: codes=codes[::-1]
    lead=("用户对两件商品做了哪种修改？" if j==0 else
          "请分别判断最终的颜色和尺码归属，再选择与最终状态完全等价的一项。")
    prompt=case(i)[-1]+"\n"+lead+"忽略已经在表单处理的地址。只输出 choice 从0到3。\n"
    return codes,dict(prompt=prompt+"\n".join(f"{k} {DESC[g]}" for k,g in enumerate(codes)),n=4)


def resolve(mode,a,b,ask):
    if a is None or (mode=="stop" and a!=b): return None
    if mode in ("one","stop","full"): return a
    if mode not in MODES: raise ValueError("arm")
    if mode=="dispute" and a==b: return a
    bit=1 if mode=="color" or (mode=="dispute" and b is not None and (a^b)&1) else 2
    answer=ask(bit)
    if answer is None: return None
    return (a&~bit)|(bit if answer else 0)


def evaluate(rows):
    if sorted(i for i,_,_ in rows)!=list(range(N)): raise ValueError("keys")
    out={m:Counter() for m in MODES}
    records=[]
    for i,a,b in rows:
        raw,v,target,_=case(i)
        one=[]
        for m,s in out.items():
            s["calls"]+=2 if m in ("dispute","stop") else 1
            def ask(bit):
                s["asked"]+=1
                # 脚本用户只返回“颜色是否互换”或“尺码是否互换”一比特。
                pos=0 if bit==1 else 1
                return target[pos]!=raw[pos]
            g=resolve(m,a,b,ask)
            if g is None:
                s["stop"]+=1
                one.append(0)
                continue
            bundle=edit(raw,g,v)
            if m=="full": s["asked"]+=1
            grant=renew((3,bundle),lambda rev,x:rev==3 and (m!="full" or x==target))
            result=commit(grant,3,bundle)
            if result is None:
                s["stop"]+=1
                one.append(0)
            else:
                ok=result[1]==target
                s["ok" if ok else "wrong"]+=1
                one.append(int(ok))
        records.append(one)
    summary={k:{f:v[f] for f in ("calls","asked","ok","wrong","stop")} for k,v in out.items()}
    for j,m in enumerate(MODES):
        summary[m].update(wins=sum(r[3]>r[j] for r in records),losses=sum(r[3]<r[j] for r in records))
    return summary


def run(device):
    meta={}
    a=SimpleNamespace(gpu=device,volume="ollama",image=IMAGE,digest=DIGEST[MODEL])
    keys=list(range(N))
    Random(824210).shuffle(keys)
    rows=[]
    with worker(a,meta) as w:
        for i in keys:
            votes=[]
            for j in (0,1):
                codes,slot=packet(i,j)
                z=infer(w,MODEL,slot,710200+2*i+j)["value"]
                votes.append(None if z is None else codes[z])
            rows.append([i,*votes])
    return dict(model=MODEL,digest=meta["digest"],image=IMAGE,ollama=meta["ollama"],
                device=device,gpu_bytes=meta["gpu_bytes"],rows=rows,summary=evaluate(rows))


if __name__=="__main__":
    print(json.dumps(run(int(sys.argv[1]) if len(sys.argv)>1 else 0),
                     sort_keys=True,separators=(",",":")))
