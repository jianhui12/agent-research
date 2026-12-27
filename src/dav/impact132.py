"""Insist on checking the common source, even with quiet local checks."""


def probe(z):
    return z.alarm or z.leaf or z.count==z.width
