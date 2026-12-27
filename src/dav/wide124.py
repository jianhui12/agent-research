"""Request each leaf only after the last upstream decision."""
from dataclasses import replace
from .wide123 import RULE as previous

RULE=replace(previous,early=False)
