"""Use a strictly better visible band as a local contradiction."""
from .impact138 import probe as previous

use_bands=True


def probe(z):
    return z.better or previous(z)
