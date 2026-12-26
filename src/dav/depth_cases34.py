"""A finite family with both strict sign reversals and conflicting objectives."""
from .budget_manager import BudgetManager
from .graph import DependencyGraph
from .objective import ObjectiveConfig,TaskTarget
from .state import DAVState

PARAMETERS=(5,10,15,18,20,22,25,30,32,35)


def example(percent):
    g=DependencyGraph()
    for name,fee,p in zip("ABC",(1,3,3),(.1,.1,percent/100)):
        g.add_logical_node(name)
        g.add_version(name,intrinsic_error_prob=1.,repair_cost=fee,
            verify_cost=1,repair_success_prob=1.,repair_residual_error_prob=p,
            verifier_sensitivity=1.,verifier_specificity=1.)
    s=DAVState(g,BudgetManager(1,8),recovery_semantics="transactional")
    c=ObjectiveConfig(tuple(TaskTarget(u,w,20.) for u,w in zip("ABC",(5,9,13))),
                      lambda_v=.1,lambda_r=.1)
    return s,c


def differential(percent):
    from .source_audit32 import compare
    s,c=example(percent)
    p=percent/100
    ref=compare(s,c,"B@v1","C@v1")
    assert ref["switch"]
    first=p*(4.9-13*p)-.1
    assert abs(ref["backup"]-first)<1e-8 and first>0
    assert abs(ref["full"][0]-(first-.34))<1e-8
    assert abs(ref["full"][1]-.081*(1-p))<1e-8
    return dict(top="constructed",grid=False,accuracy=1.,propagation=0.,
                percent=percent,**ref)
