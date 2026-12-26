"""Double-price rollback spend throughout the verification subtree."""
import numpy as np
from .pair_v0938 import PortfolioLaw, audit, EXTRA
from .pair_v0939 import Direct


def adjusted(g,wide,rate):
    return g-rate*np.asarray(wide)[None,:]


class PricedLaw(PortfolioLaw):
    def __init__(self,*args):
        super().__init__(*args)
        self.g=adjusted(self.g,self.wide,self.c.lambda_r)


class Priced(Direct):
    law_class=PricedLaw


def make(u,c,limit):
    return Priced(c,limit)


ARMS={"fast":None,"v40":Priced}
