"""A one-sided measurement margin for optional paid probes."""
from .impact136 import probe as previous
from .impact133 import ambiguity


def probe(z):
    return previous(z) or (z.choices>1 and ambiguity(z)*z.loss>=.9*z.cost)
