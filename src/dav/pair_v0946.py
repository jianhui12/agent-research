"""An independent unpriced V1 stop gate on the same posterior."""
from copy import copy
from .pair_moments import Menu
from .pair_v0945 import HarmAware, audit, EXTRA


def unpriced(m):
    law=copy(m.law)
    law.g=law.g+law.damage
    return Menu(m.s,law,m.vs).v1


class Checked(HarmAware):
    def policy(self,m):
        result=super().policy(m)
        if result[1]!="stop":
            return result
        raw=unpriced(m)
        if raw[0]<=1e-8:
            return result
        m.meta.update(reopened=1,priced_stop=result[0])
        if raw[1]=="recover":
            i=m.law.sources.index(raw[2])
            wide=len(m.law.cover[i])>=3
            m.meta.update(upstream=int(wide),local=int(not wide),
                          exposure=float(m.law.wide[i]))
        return raw


def make(u,c,limit):
    return Checked(c,limit)


ARMS={"fast":None,"v46":Checked}
EXTRA=EXTRA+("reopened",)
