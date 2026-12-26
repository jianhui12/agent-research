import pytest
from dav.budget_manager import BudgetManager
from dav.graph import DependencyGraph
from dav.objective import ObjectiveConfig,TaskTarget
from dav.source_audit32 import compare
from dav.state import DAVState


@pytest.mark.parametrize("nodes,r,cost,weights,local,complete",[
    ("AZ",2,1,[.5,1.2],.04,.04),
    ("ABCDZ",4,2,[4.9,4.1,4.1,4.1,10.4],.09,-3.)])
def test_explicit_switch(nodes,r,cost,weights,local,complete):
    g=DependencyGraph()
    for name in nodes:
        g.add_logical_node(name)
        g.add_version(name,intrinsic_error_prob=1.,repair_cost=cost if name=="Z" else 1,
            verify_cost=1,repair_success_prob=1.,repair_residual_error_prob=.5 if name=="Z" else 0.,
            verifier_sensitivity=1.,verifier_specificity=1.)
    s=DAVState(g,BudgetManager(1,r),recovery_semantics="transactional")
    c=ObjectiveConfig(tuple(TaskTarget(u,w,20.) for u,w in zip(nodes,weights)),
                      lambda_v=.01,lambda_r=.1)
    r=compare(s,c,"A@v1","Z@v1")
    assert r["switch"]
    assert r["local"][0]==pytest.approx(local)
    assert r["full"][0]==pytest.approx(complete)
    if len(nodes)>2:
        assert r["backup"]==pytest.approx(0.,abs=1e-8)
