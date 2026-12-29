"""在一笔完整交易的可行集合上寻找最小区分字段，保留所有未问条件的未知状态。"""
from copy import deepcopy
from itertools import combinations, permutations
import re

from .choice_context import Context
from .choice_evidence import recover
from .intent_guard import adjacent, withdrawal
from .intent_scope import ticket, valid
from .open_space import RETURN
from .op_policy import lookup


def cover(columns):
    """每列是相同顺序下各笔可行交易的字段值。只精确搜索至多 12 个字段。"""
    if not columns or len(columns)>12:
        return ()
    n=len(columns[0])
    if not 2<=n<=64 or any(len(row)!=n for row in columns):
        return ()
    masks=[]
    for values in columns:
        m=0
        for i,j in combinations(range(n),2):
            m=(m<<1) | int(values[i]!=values[j])
        masks.append(m)
    all_pairs=(1<<(n*(n-1)//2))-1
    for k in range(1,len(columns)+1):
        for subset in combinations(range(len(columns)),k):
            total=0
            for j in subset:
                total |= masks[j]
            if total==all_pairs:
                return subset
    return ()


def reduced(queries):
    fields=[q for q in queries if q["kind"]=="field"]
    indexes=cover([q["groups"] for q in fields])
    if not 2<=len(indexes)<len(fields):
        return
    chosen=[fields[i] for i in indexes]
    labels=[]
    for q in chosen:
        match=re.fullmatch(r"For the (.+?), what (.+?) should the replacement have\?.*",q["prompt"])
        if not match:
            return
        labels.append(match[1]+" ("+match[2]+")")
    # 索引只表示现有方案的投影，不告诉用户有几个内部候选。
    groups=list(zip(*(q["groups"] for q in chosen)))
    if len(set(groups))!=len(groups):
        return
    prompt=("What specifications should I use for "+" and ".join(labels)+
            "? Please also tell me any other requirements or corrections.")
    return dict(kind="joint",fields=len(chosen),groups=list(range(len(groups))),
                prompt=prompt,reduced=True)


def new_return(h,old):
    """明确给出替代清单才替换整份退货范围。不能把仅提到的一个商品当作全部。"""
    if (not adjacent(h,old) or old["action"]["name"]!=RETURN or valid(h,old)
            or withdrawal(h[-1][1])):
        return None
    original=old["action"]
    order=lookup(h)[2].get(original["kwargs"]["order_id"],{})
    items=order.get("items",[])
    name=lambda x:" ".join(x["name"].lower().split())
    if (not 1<=len(items)<=12 or len(set(name(i) for i in items))!=len(items)
            or len(set(i["item_id"] for i in items))!=len(items)):
        return None
    s=" ".join(h[-1][1].lower().replace("’","'").split())
    lead=(r"(?:(?:actually|instead)[,. ]+)?(?:i have a correction[:., ]+)?"
          r"(?:please )?(?:update (?:the |my )?return to (?:cover|include) only|"
          r"i only want to return|i'd like to return only|only return|return only) ")
    matches=set()
    for k in range(1,min(3,len(items))+1):
        for subset in permutations(items,k):
            terms=[r"(?:the )?"+re.escape(name(i)) for i in subset]
            if re.fullmatch(lead+r"(?:, |,? and )".join(terms)+r"[.!]?",s):
                matches.add(tuple(i["item_id"] for i in items if i in subset))
    if len(matches)!=1:
        return None
    b=deepcopy(original)
    b["kwargs"]["item_ids"]=list(next(iter(matches)))
    if b!=original and ticket(h,b):
        return b


class Proposal(Context):
    def __init__(self,arm,*args):
        if arm not in ("v46","fixed46","short46","freeze46"):
            raise ValueError(arm)
        super().__init__({"fixed46":"fixed45","freeze46":"freeze45"}.get(arm,"v45"),*args)
        self.basic=arm=="short46"

    def plan(self,h,prior):
        z=super().plan(h,prior)
        proposal=new_return(h,self.expired) if prior else None
        if proposal and proposal["kwargs"]["order_id"]==self.oid:
            z=dict(oid=self.oid,operation=RETURN,choices=[proposal],read=None,missing=None)
            self.note("relist46",index=len(h))
        else:
            updated=recover(h,prior,self.oid,z)
            if updated!=z:
                self.note("recovered46",index=len(h))
                z=updated
        if len(z["choices"])>1 and z.get("queries"):
            compact=reduced(z["queries"])
            if compact:
                self.note("cover46",index=len(h),fields=compact["fields"],n=len(z["choices"]))
                z=dict(z,queries=z["queries"]+[compact])
        self.current=z
        return z

    def form_for(self,mode,verbose):
        # 普通/紧凑模板对各臂字节相同。关闭长复述不改变问法。
        base={"offer":"choice_status","renew":"choice_revised",
              "fast":"review_fast" if verbose else "choice_fast","retry":"review_retry"}[mode]
        return base if self.basic else "proof_"+base

    def run(self,h,left):
        # 不再需要取消服务与不再需要该商品是相反请求。
        if h[-1][0]=="customer" and re.search(
                r"\b(?:no longer (?:need|want)|don't want|do not want) "
                r"(?:(?:this|the|my) )?(?:order (?:to be )?cancelled|order (?:to be )?canceled|"
                r"(?:to )?cancel|(?:order )?cancellation)\b",h[-1][1].lower().replace("’","'")):
            if self.ticket:
                self.note("invalidated",index=len(h))
            self.ticket=self.expired=self.waiting=None
            self.note("withdrawn",index=len(h))
            return self.pause()
        return super().run(h,left)
