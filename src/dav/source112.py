"""Start upstream on paths with local disagreement."""


def probe(v,i):
    return bool(v.changed(i))


def allow(v,i,y):
    return True
