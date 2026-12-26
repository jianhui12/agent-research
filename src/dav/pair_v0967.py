"""Project the old joint posterior on demand, preserving axis order."""
from functools import partial
from types import SimpleNamespace
from .coupled_terminal import Endgame,audit,EXTRA
from .pair_v0964 import certify
from .pair_v0965 import live
from .pair_v0966 import integrate,vector


def project(law,incoming,need):
    retain=set(need)
    for edges in incoming.values():
        retain.update(edges)
    remove=tuple(i for i,u in enumerate(law.axes) if u not in retain)
    if not remove:
        return law
    axes=tuple(u for u in law.axes if u in retain)
    mass=law.mass.reshape((2,)*len(law.axes)).sum(axis=remove).reshape(-1)
    return SimpleNamespace(axes=axes,mass=mass)


projected=partial(integrate,project=project)


def compact(law,t):
    return vector(law,t,projected)


class Separator(Endgame):
    solver=staticmethod(lambda law,t:certify(law,t,live,compact))


def make(u,c,limit):
    return Separator(c,limit)


ARMS={"fast":None,"v67":Separator}
