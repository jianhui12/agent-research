"""End-to-end differential tests against independent exhaustive V2R1."""
import pytest
from dav.budget_manager import BudgetManager
from dav.graph import DependencyGraph
from dav.joint_planner import JointPlanner
from dav.objective import ObjectiveConfig,TaskTarget
from dav.state import DAVState
from dav.pair_moments import Rolling,single,two


def example(copy=False,sen=1.,spe=1.,budget=2,prob=1.):
    g=DependencyGraph()
    for node in ("T","A","B"):
        g.add_logical_node(node)
        duplicate=copy and node=="B"
        g.add_version(node,intrinsic_error_prob=0. if duplicate else .2,
            repair_success_prob=prob,recompute_success_prob=1.,repair_residual_error_prob=0.,
            repair_cost=1,recompute_cost=1,verify_cost=4 if node=="T" else 1,
            verifier_sensitivity=sen,verifier_specificity=spe)
        if node!="T":
            a="A@v1" if duplicate else "T@v1"
            g.record_execution("source"+node,"compute",[a],[node+"@v1"],
                edge_metadata={(a,node+"@v1"):{"propagation_prob":1. if duplicate else .75}})
    g.validate_graph()
    return DAVState(g,BudgetManager(budget,3),recovery_semantics="transactional"),ObjectiveConfig(
        (TaskTarget("T",1,2),),lambda_v=.005,lambda_r=.2)


@pytest.mark.parametrize("copy",[False,True])
@pytest.mark.parametrize("params",[(1.,1.,2,1.),(.2,.13,2,.7),(.5,.5,2,.3),(.9,.87,1,.9)])
def test_tree(copy,params):
    s,c=example(copy,*params)
    for depth,search in [(1,single),(2,two)]:
        p=Rolling(c,96,search)
        p.decide(s)
        exact=JointPlanner(c,verification_depth=depth,recovery_depth=1,reuse_recovery=False).decide(s)
        t=p.log[0]
        assert t["loss"]-t["gain"]==pytest.approx(exact.expected_total,abs=1e-9)
        if params[0]==1.:
            assert t["gain"]==pytest.approx(.0254 if not copy and depth==2 else 0.)


def test_conditional_replanning():
    s,c=example()
    p=Rolling(c,96,two)
    d=p.decide(s)
    assert d.action_kind=="verify"
    s.record_verification(d.version_id,"fail")
    d=p.decide(s)
    assert d.action_kind=="verify" and p.log[-1]["spent"]==0
    s.record_verification(d.version_id,"fail")
    assert p.decide(s).version_id=="T@v1"
