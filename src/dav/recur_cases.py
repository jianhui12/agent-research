"""冻结双商品、两次撤回的自然语言交互与独立客户划分。"""
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
from random import Random

DEV=(("饭盒","白色","浅灰"),("抱枕","天蓝","橙色"),("地垫","短款","长款"))
TEST=(("雨衣","藏青","浅绿"),("保温杯","磨砂","亮面"),("手提包","驼色","纯黑"),
      ("耳机","入耳式","半入耳式"),("桌灯","暖光","白光"),("围巾","纯色","格纹"),
      ("旅行箱","二十寸","二十四寸"),("床单","米白","浅紫"),("运动鞋","网面","皮面"),
      ("笔记本","横线","方格"),("咖啡杯","陶瓷","玻璃"),("风衣","短版","长版"))
N=48
STREAMS=8
SEED="dav-124-nl-new-193711-"
# 测试组每种故障段数只在环境端可见。总错数相同。
RUNS=(2,4,1,6,3,8,2,5)


def composition(n,p,r):
    boundaries=[0]+sorted(r.sample(range(1,n),p-1))+[n]
    return [b-a for a,b in zip(boundaries,boundaries[1:])]


def bursts(n,b,l,r):
    if not b and not l:
        return [0]*n
    if not 1<=b<=min(l,n-l+1):
        raise ValueError("segments")
    gaps=composition(n-l+2,b+1,r)
    gaps[0]-=1
    gaps[-1]-=1
    a=[0]*gaps[0]
    for k,z in zip(composition(l,b,r),gaps[1:]):
        a.extend([1]*k+[0]*z)
    return a


def tape(part,s):
    if part=="dev" and s==0:
        return [0,1,1,0,0,0,1,0]
    if part=="test" and 0<=s<STREAMS:
        return bursts(N,RUNS[s],16,Random(SEED+"fault"+str(s)))
    raise ValueError("unknown split")


def setbit(x,f,v):
    return (x & ~(1<<f)) | (v<<f)


@dataclass(frozen=True)
class Case:
    uid:str
    items:tuple
    first:int
    miss:int
    mid:int
    mid_f:int
    final:int
    field:int
    bad:int
    style:int
    order:tuple
    edits:tuple

    def name(self,f):
        return self.items[f][0]

    def value(self,f,g):
        return self.items[f][1+((g>>f)&1)]

    def both(self,g):
        return "、".join(self.name(f)+"选"+self.value(f,g) for f in (0,1))

    def utter(self):
        f=1-self.miss
        a,v=self.name(f),self.value(f,self.first)
        h=self.mid_f
        b,w=self.name(h),self.value(h,self.mid)
        j=self.field
        c,x=self.name(j),self.value(j,self.final^(self.bad<<j))
        y=self.value(j,self.final^((1-self.bad)<<j))
        link="刚才说的那件" if j==h else "另外那件"
        if self.style<0:
            return (f"先换两样。{a}要{v}。",f"撤销。{b}要{w}，另一件照旧。",f"撤销刚才的批准，{c}要{x}，其余照旧。")
        p=(f"两件都得帮我换一下，{a}的话，我挺中意{v}的。",
           f"想把这单里的两件都换掉，先说{a}吧，我挑{v}。",
           f"我想给这两件都换个款。{a}就拿{v}的，别的你再问我。")[self.style%3]
        q=(f"等一下，先别照上份下单。我重新想了想，{b}给我换成{w}，剩下的沿用原先说的。",
           f"先前点的同意我收回。只动一下{b}，改选{w}就好。",
           f"上一版先作废吧。另一样别碰，倒是{b}，我想换成{w}。")[self.style//2]
        last=(f"还得麻烦你重开一版。{c}最后定{x}，其余沿用上一版。",
              f"刚点确认那份也别发。{c}我不要{y}，还是选{x}。别动另一件。",
              f"等等，我再撤回一次。{link}我定{x}，其余就按刚确认的。",
              f"又想了一下，{c}用{x}吧。其余照旧。上次的确认先撤掉。",
              f"这份也先别提交。{link}别给我拿{y}，另一个选项才对，剩下的不改。",
              f"先把同意撤了吧。{c}最终我要{x}，另一样照前稿来。")[self.style]
        return p,q,last

    def reply(self,f):
        return f"{self.name(f)}啊，麻烦挑{self.value(f,self.first)}。"


def cases(part):
    pool=DEV if part=="dev" else TEST
    for s in range(1 if part=="dev" else STREAMS):
        for i,bad in enumerate(tape(part,s)):
            key=f"{SEED}{part}-{s}-{i}"
            r=Random(key)
            pair=tuple(r.sample(pool,2))
            a=r.randrange(4)
            h,j=r.randrange(2),r.randrange(2)
            m=a^(1<<h)
            # 末次既可确认原值，也可改变。观察值不能靠固定反转恢复。
            z=setbit(m,j,r.randrange(2))
            yield Case(key,pair,a,r.randrange(2),m,h,z,j,bad,-1 if part=="dev" else r.randrange(6),
                       tuple(r.sample(range(4),4)),tuple(r.sample(range(4),4)))


def manifest():
    out={}
    for p in ("dev","test"):
        rows=list(cases(p))
        raw=json.dumps([asdict(x) for x in rows],sort_keys=True,separators=(",",":"))
        out[p]=[len(rows),sha256(raw.encode()).hexdigest()]
    return out


if __name__=="__main__":
    print(json.dumps(manifest(),sort_keys=True,separators=(",",":")))
