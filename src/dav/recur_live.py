"""双撤回闭环。冻结每轮真实模型答复，主要策略在线接收付费反馈。"""
from types import SimpleNamespace
from .tau_worker import Q,G,worker,infer,DIGEST
from .tide_blind import IMAGE
from .crest_orders import ROOT, TOOL
from .tau_tasks import Sandbox, PIN
from .recur_cases import cases, manifest, N, setbit
import sys
import json


class Grant:
    """只批准本客户、此订单、此版本的具体改款参数。消费即失效。"""
    def __init__(self,uid):
        self.uid=uid
        self.version=0
        self.token=None

    def revoke(self):
        self.version+=1
        self.token=None

    def sign(self,code,yes=True):
        self.token=(self.uid,self.version,code) if yes and type(code)==int and code in range(4) else None

    def spend(self,uid,code):
        ok=self.token==(uid,self.version,code)
        self.token=None
        return ok


def initial(c):
    order="#"+c.uid
    data=dict(users={c.uid:dict(payment_methods={"card":dict(source="credit_card")},orders=[order])},
              orders={order:dict(user_id=c.uid,order_id=order,items=[],payment_history=[],status="pending")},
              products={})
    for f,item in enumerate(c.items):
        pid=str(f)
        old=pid+"x"
        variants={}
        for j,value in enumerate(("标准",)+item[1:]):
            vid=old if not j else pid+str(j-1)
            variants[vid]=dict(price=100+30*f+(0,-10,15)[j],available=True,options={"款式":value})
        data["products"][pid]=dict(name=item[0],variants=variants)
        data["orders"][order]["items"].append(dict(product_id=pid,name=item[0],item_id=old,
                                          price=100+30*f,options={"款式":"标准"}))
    return data


def execute(fn,c,g):
    data=initial(c)
    receipt=fn(data=data,order_id="#"+c.uid,item_ids=["0x","1x"],
               new_item_ids=["0"+str(g&1),"1"+str(g>>1)],payment_method_id="card")
    if receipt.startswith("Error") or json.loads(receipt)!=data["orders"]["#"+c.uid]:
        raise ValueError("receipt")
    return data


def transact(fn,c,row,chosen,expired=False):
    q,a,m,*_=row
    token=Grant(c.uid)
    if min(q,a,m)<0:
        return -1
    token.sign(a)
    token.revoke()
    assert not token.spend(c.uid,a)
    token.sign(m)
    token.revoke()
    if expired:
        assert not token.spend(c.uid,m)
        return -1
    token.sign(chosen)
    ok=token.spend(c.uid,chosen)
    assert not token.spend(c.uid,chosen)
    if not ok:
        return -1
    actual=execute(fn,c,chosen)
    gold=execute(fn,c,c.final)
    return int(actual==gold)


def interact(c,predict):
    a,b=c.items
    first,second,last=c.utter()
    info=("你是改款客服。订单有两件商品，各有两种新款可选。"
          +a[0]+"可选"+a[1]+"或"+a[2]+"；"+b[0]+"可选"+b[1]+"或"+b[2]+"。\n")
    text=info+"客户："+first
    q=predict(text+"\n还缺哪件的偏好？0 问"+a[0]+"，1 问"+b[0]+"。",2)
    def bail(*x):
        return list(x)+[-1]*(7-len(x))
    if q<0:
        return bail(q)
    text+="\n客服：那"+c.name(q)+"呢？\n客户："+c.reply(q)
    pairs="\n".join(f"{j} {c.both(v)}" for j,v in enumerate(c.order))
    def choose(t):
        z=predict(t+"\n按客户当前有效要求选择完整新订单的编号。\n"+pairs,4)
        return c.order[z] if z>=0 else -1
    draft=choose(text)
    if draft<0:
        return bail(q,draft)
    def approve(g):
        return "\n客服："+c.both(g)+"，您批准这一版吗？\n客户：同意这一版。"
    text+=approve(draft)+"\n客户："+second
    mid=choose(text)
    if mid<0:
        return bail(q,draft,mid)
    text+=approve(mid)+"\n客户："+last
    whole=choose(text)
    edits="\n".join(f"{j} 只把{c.name(v//2)}设为{c.items[v//2][1+v%2]}" for j,v in enumerate(c.edits))
    z=predict(text+"\n最后一句指定哪一项、最终要什么值？即使跟之前相同也要选它。只选该项的操作编号。\n"+edits,4)
    patch=c.edits[z] if z>=0 else -1
    exam="\n以上新提案是否违反客户当前的要求？0 符合，1 违反。"
    review=predict(text+"\n新提案："+c.both(whole)+exam,2) if whole>=0 else -1
    control=predict(info+"客户：我要"+c.both(c.first)+"。\n新提案："+c.both(c.first^(1<<c.field))+exam,2)
    return [q,draft,mid,whole,patch,review,control]


def bind(mid,patch):
    return setbit(mid,patch//2,patch%2) if min(mid,patch)>=0 else -1


def signed(c):
    return 2*c.field+((c.final>>c.field)&1)


class Pattern:
    """48 步的预定核实策略。每次净核实后前进一块，命中后立刻再核。"""
    def __init__(self,gaps=(2,)*5+(1,)*14+(0,)*6):
        self.gaps=gaps
        self.clean=0
        self.skip=gaps[0]
        self.left=24

    def ask(self):
        return self.left>0 and self.skip==0

    def update(self,hit):
        if hit is None:
            self.skip-=1
        else:
            self.left-=1
            if not hit:
                self.clean+=1
                self.skip=self.gaps[self.clean]


def result(fn,c,row,ask):
    g=bind(row[2],signed(c) if ask else row[4])
    return [int(ask),transact(fn,c,row,g)]


def stream(items,call,fn):
    out=[]
    for i,c in enumerate(items):
        if i%N==0:
            plan=Pattern()
        row=interact(c,lambda text,n:call(i,text,n))
        take=plan.ask()
        plan.update(bool(c.bad) if take else None)
        # 按版本签收，运行真实工具。本轮完成后才进入下一客户。
        a=result(fn,c,row,take)
        b=result(fn,c,row,i%2==1)
        out.append([row,a,b])
        if (i+1)%48==0:
            print("processed",i+1,file=sys.stderr,flush=True)
    return out


def run(part,device):
    args=SimpleNamespace(gpu=device,image=IMAGE,volume="ollama")
    fn=Sandbox(ROOT).tools["retail",TOOL]
    ids=list(cases(part))
    meta={}
    groups={}
    with worker(args,meta) as w:
        for model in (Q,G):
            calls=0
            def call(i,text,n):
                nonlocal calls
                calls+=1
                r=infer(w,model,dict(prompt=text+" 只给出选项序号的 JSON。",n=n),
                        (210000 if part=="dev" else 320000)+calls)
                return -1 if r["value"] is None else r["value"]
            rows=stream(ids,call,fn)
            groups[model]=dict(calls=calls,rows=rows)
            print(model,part,calls,file=sys.stderr,flush=True)
    return dict(split=part,manifest=manifest()[part],pin=PIN,image=IMAGE,models=DIGEST,
                device=device,version=meta["ollama"],vram=meta["vram"],results=groups)


if __name__=="__main__":
    print(json.dumps(run(sys.argv[1],int(sys.argv[2])),sort_keys=True,separators=(",",":")))
