"""Price only the closure not already forced by previous parent changes."""
from dataclasses import replace
from .impact137 import probe as previous
from .impact133 import ambiguity


def probe(z):
    if not z.leaf and not z.alarm and z.count<z.width and z.choices>1:
        z=replace(z,cost=z.cost+ambiguity(z)*z.future_cost)
    return previous(z)
