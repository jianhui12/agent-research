"""从局部候选域中提取最少最坏纠错量的待核草案。草案永远不是票据。"""
import re

from .lattice_review import Review, project
from .op_policy import say


def center(table):
    """半径、均匀候选下的总距离、原始下标依次决胜。"""
    if not table or not table[0] or any(row.keys()!=table[0].keys() for row in table):
        raise ValueError("inconsistent options")
    def cost(j):
        distances=[sum(row[k]!=v for k,v in table[j].items()) for row in table]
        return max(distances),sum(distances),j
    return min(map(cost,range(len(table))))


def sketch(z):
    """只展示已点名、每件已有取值证据且在售的草案，无金额、无签发。"""
    if (z.get("blocked") or not z.get("supported") or not z.get("needs")
            or not 1<=z["scope"]["width"]<=128 or not z["tables"]):
        return
    radius=0
    lines=[]
    for name,table in zip(z["names"],z["tables"]):
        r,_,j=center(table)
        radius+=r
        fields=", ".join(f"{k} {v}" for k,v in sorted(table[j].items()))
        lines.append(name+" ("+fields+")")
    q=("I still need the item details. This is a working draft only, not a request for approval. "
       "One possible combination is "+" and ".join(lines)+
       ". What should I correct or add? Please give the complete desired features for each item.")
    if z["pay"]:
        q+=" Which payment method should cover any difference?"
    return q,radius


def normalize(rows,order,prior):
    # 处理分项列表和商品类名词，保留第一人称支付、条件、否定和订单边界。
    out=[]
    for i,s in project(rows,order,prior):
        s=re.sub(r"\b(\d+)[ -](hours?|inches|inch|feet|ft|cups?) (?=battery life|diameter|length)",
                 r"\1 \2 ",s)
        s=re.sub(r"\b(?:the )?same payment method as (?:the |my )?original (?:order|purchase)\b",
                 "the original payment method",s)
        s=re.sub(r"\bpayment method (?:associated with|used in|used on) (?:that|this|the original|my original) "
                 r"(?:order|purchase)\b","original payment method",s)
        s=re.sub(r"\b(?:i'd prefer|i would prefer) (?:a |an )?(?=model with )"," ",s)
        s=re.sub(r"\b(?:from )?brand ([abc])\b",r"brand \1",s)
        s=re.sub(r"\b(?:of the|in the) (road|mountain) (?:style|type)\b",r"type \1",s)
        s=re.sub(r"\b(?:in )?(?:a )?(small|medium|large) sized\b",r"size \1",s)
        s=re.sub(r"\bdifficulty(?: level)? (?:of )?(easy|intermediate|beginner|expert)\b",r"difficulty level \1",s)
        s=re.sub(r"\b(beginner|expert|intermediate) difficulty\b(?! level)",r"\1 difficulty level",s)
        s=re.sub(r"\b(?:has|with) (?:an? )?(?:ipx4|ipx7) (?:rating for )?water resistance\b",
                 lambda m:("ipx4" if "ipx4" in m[0] else "ipx7")+" water resistance",s)
        out.append((i,s))
    return out


class Draft(Review):
    project=staticmethod(normalize)

    def __init__(self,arm,*args):
        if arm not in ("v49","direct49","freeze49"):
            raise ValueError(arm)
        super().__init__("freeze48" if arm=="freeze49" else "v48",*args)
        self.direct=arm=="direct49"
        self.previewed=False

    def memory(self):
        return super().memory()+[self.previewed]

    def form_for(self,mode,verbose):
        if self.current and self.current.get("lattice") and mode in ("offer","renew"):
            return "proof_close_"+mode
        return super().form_for(mode,verbose)

    def _select(self,h,left,ready):
        z=self.current
        slots=self.limit-len(h)//2
        if (not self.direct and not self.previewed and not self.expired and not ready
                and z.get("scope") and len(z["names"])>=2 and len(self.asked)<3
                and slots>=4 and left()>=5.):
            candidate=sketch(z)
            if candidate:
                q,radius=candidate
                self.previewed=True
                self.note("draft49",index=len(h),radius=radius,width=z["scope"]["width"])
                self.note("action47",index=len(h),action="ask",left=slots,reason="draft")
                self.note("open_ask",index=len(h),field="variant")
                self.asked.add(q)
                self.waiting=len(h)
                return say(q)
        return super()._select(h,left,ready)
