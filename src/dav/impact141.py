"""Use maximum exposed loss for unresolved ties on shared paths."""
from .impact140 import probe as previous
from .impact133 import ambiguity

use_bands=True


def probe(z):
    if z.peers>1 and z.count>1:
        price=.9*(z.cost+ambiguity(z)*z.future_cost)
        return previous(z) or z.loss>=price
    return previous(z)
