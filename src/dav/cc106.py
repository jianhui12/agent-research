"""Joint transition on paired observations, with a shared denominator."""
from .cc105 import events, gate


def estimate(items):
    # Disagreement excludes the both-correct cell for exact integer answers.
    n = len(items) + 3
    return ((1+sum(d["a"]==y for o,d,y in items))/n,
            (1+sum(o==y for o,d,y in items))/n)


def select(view, train):
    return gate(view,estimate,events(train))
