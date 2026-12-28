"""Transaction decisions use public messages and local state only."""
import json
import re
from .op_policy import V19,build as old,action,lookup,admissible,account,words,records,say,WRITES


def key(a):
    return json.dumps(a,sort_keys=True,separators=(",",":"))


class V20(V19):
    def __init__(self,*args):
        super().__init__(*args)
        self.sent=set()

    def run(self,h,left):
        reply=super().run(h,left)
        if self.ticket:
            token=key(self.ticket[2])
            if token in self.sent:
                self.note("repeat_block")
                self.ticket=None
                return say("This request is still on hold. Which detail should I change or explain before submitting it?")
            self.sent.add(token)
        return reply


def system_read(h,a):
    if a["name"]!="respond":
        return
    s=a["kwargs"]["content"].lower()
    if "?" not in s or not re.search(r"\b(?:item|product|sku)\s*(?:id|number|code)s?\b",s):
        return
    text=words(h)
    if not re.search(r"\b(exchange|swap|replace|change|modify)\b",text):
        return
    options={v["product_id"] for o in lookup(h)[2].values() for v in o.get("items",[])
             if re.search(r"\b"+re.escape(v["name"].lower())+r"\b",text)}
    if len(options)!=1:
        return
    read=action("get_product_details",product_id=options.pop())
    if not any(b==read for b,_ in records(h)):
        return read


class V21(V20):
    def plan(self,h,left):
        a=super().plan(h,left)
        read=system_read(h,a)
        if read:
            self.note("system_read")
        return read or a


TABLE={"v21":V21,"v20":V20}


def build(arm,*args):
    return TABLE[arm](*args) if arm in TABLE else old(arm,*args)
