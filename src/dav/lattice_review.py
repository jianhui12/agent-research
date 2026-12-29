"""面向一次漏答的联合问题选择。只改商品语义与询问，不替代批准判定。"""
import re

from .lattice_budget import design
from .lattice_policy import Lattice
from .op_policy import say


PAY_START=re.compile(
    r"\b(?:(?:i'd like to |i want to |please )?(?:use|charge|refund(?: it to)?) (?:the |my )?"
    r"(?:(?:same|original) )?(?:payment method|credit card|gift card|paypal)|"
    r"(?:for|if there's) any (?:difference in price|price difference))\b")
CORRECTION=re.compile(r"^(?:(?:actually|hold on|wait|no)[ ,.!]+)?i have a (?:small )?correction\b")
OTHER=re.compile(r"\b(?:all )?(?:(?:my|the) )?other preferences(?: for both items)? "
                 r"(?:stay|remain) (?:as previously requested|the same|unchanged)\b")
DEFER=re.compile(r"\b(?:i'll|i will) (?:let you know|tell you) (?:about )?(?:the |my )?"
                 r"(?:color|material|size|type|style|connectivity|capacity|length|height|storage|brand|power source|"
                 r"screen size|battery life|battery type|features|waterproof|resolution|weight range|speed settings)"
                 r"(?: preference)? (?:later|in a moment)\b")


def project(rows,order,prior):
    """保留条件与金额原文，典型支付句和格式符只在语义副本中分隔。"""
    view=[]
    for i,t in rows:
        s=t
        if any(re.fullmatch(r"(?:only (?:the )?"+re.escape(x["name"].casefold())+
                            r"|(?:the )?"+re.escape(x["name"].casefold())+r" only)[.! ]*",s)
               for x in order["items"]):
            s=re.sub(r"\bonly\b","",s)
        if prior and CORRECTION.search(s):
            # 只处理紧随明确修订的语气词。单独 wait、撤回、不同订单依旧被阻止。
            s=CORRECTION.sub("i have a correction",s)
            s=OTHER.sub(" ",s)
            s=re.sub(r"\beverything else (?:stays|remains) the same\b"," ",s)
            s=re.sub(r"(?<=\w), not (?=(?:a |an |the )?[\w-]+(?:[ .,!]|$))"," instead of ",s)
            s=re.sub(r"\binstead of (?:an? |the )?([\w-]+) one\b",r"instead of \1",s)
            s=re.sub(r"\b(?:revise|change) the ([a-z ]+?) (?:you want )?for the ([a-z -]+?) to ",
                     r"for the \2, \1 ",s)
        s=re.sub(r"\s+[-•]\s+(?=[a-z])"," ",s)
        s=re.sub(r"\b(?:before (?:the )?shipment|before (?:it|they) (?:ship|ships|are shipped))\b"," ",s)
        s=re.sub(r"\b(?:i'd like to|i want to) (?:make a few |make some )?changes to (?:my |the )?order\b",
                 "change my order",s)
        s=re.sub(r"\b(?:for )?the payment method,? (?:please )?use the one (?:associated with|used for) "
                 r"(?:(?:that|this|the|my|original) ){1,2}(?:purchase|order)\b","use the original payment method",s)
        s=PAY_START.sub(lambda m:". "+m[0],s)
        s=s.replace("ethernet-connected","ethernet").replace("apple homekit compatible","apple homekit")
        s=re.sub(r"\b(\d+(?:\.\d+)? (?:ft|feet)) high\b",r"\1",s)
        s=re.sub(r"\b(non[- ]polarized|polarized) lenses\b",r"lenses \1",s)
        s=re.sub(r"\b(?:and |with )water[- ]resistant(?=[,.!]|$)"," with water resistance",s)
        s=re.sub(r"\b(black|blue|white) dial\b(?! color)",r"\1 dial color",s)
        s=re.sub(r"\b(metal|leather|silicone) strap\b(?! material)",r"\1 strap material",s)
        # 暂未披露的字段不补默认值。句中有否定、条件或数字时保留给原解析和拒绝门。
        s=DEFER.sub(lambda m:m[0] if re.search(r"\b(?:not|if|except|unless|only|never|without|don't)\b",m[0])
                    else " ",s)
        view.append((i,s))
    return view


def select_fields(space,slots,all_fields):
    names=space["names"]
    todo=dict(space["needs"])
    fields=[todo.get(n,[]) for n in names]
    count=sum(map(len,fields))
    if (not count or space["scope"]["conflicts"] or any(not row for row in space["tables"])
            or max(map(len,fields))>10):
        return None
    required=[j for j,f in enumerate(fields) if f and not space["scope"]["support"][j]]
    # 若只剩一次问题机会则允许问完，前沿仍会丢掉冗余字段。
    budget=count if slots==4 else min(count,max(4,len(required)))
    choice=design(space["tables"],fields,budget,required)
    chosen=choice["selected"]
    if all_fields or not choice["cost"]:
        chosen=fields
    # 一次问完能区分 SKU 的字段，保留显式询问其它条件的入口。
    return dict(selected=[(n,f) for n,f in zip(names,chosen) if f],total=count,
                asked=sum(map(len,chosen)),budget=budget,worst=choice["worst"],complete=choice["complete"])


def sole(h,name):
    term=re.escape(name.casefold()).replace(r"\ ",r"[\s-]+")
    return any(r=="customer" and re.search(
        r"\b(?:only|just) (?:the )?"+term+r"\b|\b"+term+r" only\b|"
        r"^no other (?:changes|items|products)[.! ]*$",t.strip().casefold()) for r,t in h)


class Review(Lattice):
    project=staticmethod(project)

    def __init__(self,arm,*args):
        if arm not in ("v48","all48","freeze48"):
            raise ValueError(arm)
        super().__init__("freeze47" if arm=="freeze48" else "v47",*args)
        self.all_fields=arm=="all48"

    def form_for(self,mode,verbose):
        if self.current and self.current.get("lattice") and mode=="offer":
            return "proof_review_fast"
        return super().form_for(mode,verbose)

    def _select(self,h,left,ready):
        z=self.current
        if not z.get("lattice") or not z.get("scope") or z.get("blocked"):
            return super()._select(h,left,ready)
        slots=self.limit-len(h)//2
        if len(z["names"])==1 and z["basket"]>1 and not sole(h,z["names"][0]):
            # 所有商品一次性提交。既不能把未提及的商品擅自加入，也不能默认只改一件。
            only=z["names"][0]
            z["prompt"]=(f"I have the {only} on my list. What else on this order needs to change? "
                         "Name each additional item and all its desired features. "
                         f"If that's the complete list, say 'Only the {only}'.")
            z.update(missing="item",supported=False)
            self.note("scope_check48",index=len(h))
            # 不得从单件全约束、无属性缺口的情况直接走到签发分支。
            if slots<4 or z["prompt"] in self.asked or len(self.asked)>=3 or left()<5.:
                self.note("action47",index=len(h),action="stop",left=slots,reason="open_scope")
                return self.pause()
            self.note("action47",index=len(h),action="ask",left=slots,reason="open_scope")
            self.note("open_ask",index=len(h),field="item")
            self.waiting=len(h)
            self.asked.add(z["prompt"])
            return say(z["prompt"])
        if slots>=4 and len(self.asked)<3 and z["needs"]:
            q=select_fields(z,slots,self.all_fields)
            if q:
                detail=" and ".join(n+" ("+", ".join(keys)+")" for n,keys in q["selected"])
                prompt=("What do you want for "+detail+"? Include any other requirements or corrections.")
                if z["pay"]:
                    prompt+=" Which payment method should cover any difference?"
                if prompt not in self.asked:
                    z["prompt"]=prompt
                    self.note("partition48",index=len(h),**{k:v for k,v in q.items() if k!="selected"})
        return super()._select(h,left,ready)
