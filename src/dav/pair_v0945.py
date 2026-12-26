"""Condition adverse increments on the joint old/new outcomes."""
import numpy as np
from .pair_moments import joint,loss_grid
from .pair_v0942 import ScreenLaw
from .pair_v0944 import Exchange, audit, EXTRA


def adverse(q,old,new,remove,mass):
    numerator=(q*np.maximum(new-old,0.)).sum(axis=remove).reshape(-1)
    return np.divide(numerator,mass,out=np.zeros_like(numerator),where=mass>0)


class HarmLaw(ScreenLaw):
    def __init__(self,*args):
        self.terms={}
        super().__init__(*args)
        self.damage=np.zeros_like(self.g)
        for j,h in self.terms.items():
            self.damage[:,j]=h
        self.g-=self.damage

    def _joint_provider(self,s,obs,keep):
        axes,q=joint(s,obs,keep)
        if hasattr(self,"mass"):
            shape=tuple(2 if x in self.axes else 1 for x in axes)
            remove=tuple(j for j,x in enumerate(axes) if x not in self.axes)
            k=len(self.pc)-1
            self.terms[k]=self.pc[k]*adverse(q,self.old.reshape(shape),
                              loss_grid(s,self.c,axes),remove,self.mass)
        return axes,q


class HarmAware(Exchange):
    law_class=HarmLaw


def make(u,c,limit):
    return HarmAware(c,limit)


ARMS={"fast":None,"v45":HarmAware}
