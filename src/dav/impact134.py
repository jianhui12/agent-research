"""Compare a weighted loss proxy to past wall time in within-graph units."""
from .impact133 import mandatory,ambiguity


def probe(z):
    return mandatory(z) or ambiguity(z)*z.loss>=z.cost
