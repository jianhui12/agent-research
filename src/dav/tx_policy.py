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


TABLE={"v20":V20}


def build(arm,*args):
    return TABLE[arm](*args) if arm in TABLE else old(arm,*args)
