"""Bound the chance of sacrificing a successful post-transaction state."""
from math import inf
from .pair_v0968 import Reopen,audit,EXTRA
from .pair_v0969 import report


def suffix_stats(a,changes,events):
    anchor=a["error"]-sum(changes[1:])
    assert -1e-8<=anchor<=60+1e-8 and a["blocked"]==0
    loss=int(bool(events) and anchor==0 and a["error"]>0)
    save=int(bool(events) and anchor>0 and a["error"]==0)
    phase="cm" if events and events[0].transaction_status=="committed" else "rb"
    return dict(anchor_n=int(bool(events)),anchor_loss=loss,anchor_save=save,
                anchor_amount=loss*a["error"],anchor_rescued=save*anchor,
                cm_loss=loss*int(phase=="cm"),rb_loss=loss*int(phase=="rb"),
                cm_save=save*int(phase=="cm"),rb_save=save*int(phase=="rb"))


def fits(used,inc,bounds):
    return tuple(u+x<=b+1e-10 for u,x,b in zip(used,inc,bounds))


class Budget(Reopen):
    caps=(.05,inf)
    paid=(0.,0.)

    def policy(self,m):
        self.current=m
        return super().policy(m)

    def debit(self,t):
        return max(0.,t["lost"]),max(0.,t["rise"])

    def decline(self,a,t):
        for k in ("lost","rise","saved","severity","decrease"):
            t.pop(k,None)
        self.pending=None
        self.previous=None
        t.update(plan=["stop",None],proposed_gain=t["gain"],gain=0.,cut=1)
        a.action_kind,a.version_id,a.reason="stop",None,"continuation risk limit"
        return a

    def decide(self,s):
        a=super().decide(s)
        t=self.log[-1]
        if self.stage=="root":
            return a
        if a.action_kind=="verify":
            m=self.current
            i=m.vs.index(a.version_id)
            report(m,i,m.side[i].round(11).argmax(1))
            t.update({k:m.meta[k] for k in ("tested","branch_cost","branch_lost",
                                          "branch_damage","branches")})
        if a.action_kind=="recover":
            inc=self.debit(t)
            ok=fits(self.paid,inc,self.caps)
            if not all(ok):
                t.update(blockedP=int(not ok[0]),blockedD=int(not ok[1]))
                return self.decline(a,t)
            self.paid=tuple(u+x for u,x in zip(self.paid,inc))
            t.update(pay_p=inc[0],pay_d=inc[1])
            assert all(x<=b+1e-9 for x,b in zip(self.paid,self.caps))
        return a


EXTRA=EXTRA+("pay_p","pay_d")


def make(u,c,limit):
    return Budget(c,limit)


ARMS={"fast":None,"v70":Budget}
