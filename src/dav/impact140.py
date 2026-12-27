"""Do not disturb the sole admissible entry of the best available band."""
from .impact139 import probe as previous

use_bands=True


def probe(z):
    if not z.alarm and not z.better and z.peers==1:
        return False
    return previous(z)
