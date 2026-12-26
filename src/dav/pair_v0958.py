"""Full exact expansion and both terminal paths under common noise."""
from .coupled_terminal import Anchor,Force,Endgame,audit,EXTRA


ARMS={"fast":None,"anchor":Anchor,"force":Force,"v58":Endgame}


def make(u,c,limit):
    return ARMS[u](c,limit)
