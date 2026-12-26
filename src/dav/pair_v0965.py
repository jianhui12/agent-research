"""Discount a leak only if its downstream consequences can be excluded."""
from functools import lru_cache
from math import prod
from .coupled_terminal import Endgame,audit,EXTRA
from .pair_v0964 import certify


def attenuation(graph,targets,fresh,boundary):
    @lru_cache(None)
    def reach(u):
        if u in targets:
            return 1.
        return 1.-prod(1.-graph.edges[u,v]["propagation_prob"]*reach(v)
                       for v in graph.successors(u) if v in fresh)
    return {u:1.-reach(u)*(1.-a) for u,a in boundary.items()}


def live(law,g,fresh,boundary):
    targets={g.logical_nodes[name].current_version_id for name in law.targets}
    return attenuation(g.graph,targets,fresh,boundary)


class Reach(Endgame):
    solver=staticmethod(lambda law,t:certify(law,t,live))


def make(u,c,limit):
    return Reach(c,limit)


ARMS={"fast":None,"v65":Reach}
