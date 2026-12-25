from .pair_moments import single,two


def protect(m):
    proposal=m.exact()
    if m.v1[1]=='recover' and proposal[1]=='verify':
        m.meta.update(guarded=1,foregone=proposal[0]-m.v1[0])
        return m.v1
    return proposal


ARMS={"fast":None,"one":single,"two":two,"guard":protect}
EXTRA=("guarded","foregone")
