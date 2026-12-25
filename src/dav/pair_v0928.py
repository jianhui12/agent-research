from .pair_v0927 import solve,third


def horizon(m):
    return solve(m,m.n)


def audit(r):
    a,b=[r['arms'][u]['trace'][0] for u in ('third','all')]
    assert b['gain']>=a['gain']-1e-8
    r['arms']['all'].update(root_delta=b['gain']-a['gain'],
                            root_better=int(b['gain']>a['gain']+1e-8))


ARMS={'fast':None,'third':third,'all':horizon}
EXTRA=('states','triples')
