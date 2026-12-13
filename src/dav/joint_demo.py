"""可独立运行的两节点理论反例：python -m dav.joint_demo。"""
from .budget_manager import BudgetManager
from .graph import DependencyGraph
from .joint_planner import JointPlanner, forced_exact_value
from .objective import ObjectiveConfig, TaskTarget
from .state import DAVState


def make_counterexample(*, upstream_only=False):
    graph = DependencyGraph()
    graph.add_logical_node("A")
    graph.add_logical_node("B")
    graph.add_version("A", intrinsic_error_prob=.2, verifier_sensitivity=1,
                      verifier_specificity=1, repair_success_prob=1,
                      repair_residual_error_prob=0, repair_cost=1,
                      recompute_cost=1, verify_cost=100 if upstream_only else 2)
    q = 0 if upstream_only else .2
    graph.add_version("B", intrinsic_error_prob=q, verifier_sensitivity=1,
                      verifier_specificity=1, recompute_success_prob=1,
                      recompute_intrinsic_error_prob=q, recompute_cost=1,
                      repair_cost=1, verify_cost=1, metadata={"repair_mode": "replay"})
    graph.record_execution("initial", "tool", ["A@v1"], ["B@v1"],
                           edge_metadata={("A@v1", "B@v1"): {"propagation_prob": 1}})
    graph.validate_graph()
    state = DAVState(graph, BudgetManager(1 if upstream_only else 3, 2))
    config = ObjectiveConfig((TaskTarget("B", 20, 30),), .5, 3)
    return state, config


def main():
    state, config = make_counterexample()
    forced = forced_exact_value(state, config, verification_depth=3)
    full = JointPlanner(config, verification_depth=3, recovery_depth=2).decide(state)
    cached = JointPlanner(config, verification_depth=2, recovery_depth=1).decide(state)
    uncached = JointPlanner(config, verification_depth=2, recovery_depth=1,
                            reuse_recovery=False).decide(state)
    print(f"强制恢复完整预算最优值: {forced:.6f} (理论 4.52)")
    print(f"联合完整预算最优值: {full.expected_total:.6f} (理论 3.98)")
    for name, d in (("复用", cached), ("不复用", uncached)):
        print(f"{name}: J={d.expected_total:.6f}, 首动作={d.action_kind}:{d.version_id}, "
              f"搜索状态={d.search_states}, 恢复引擎重放={d.recovery_replays}")
    state, config = make_counterexample(upstream_only=True)
    for restricted in (False, True):
        d = JointPlanner(config, verification_depth=1, recovery_depth=1,
                         failed_only=restricted).decide(state)
        print(f"跨节点恢复反例：仅直接 Fail={restricted}, J={d.expected_total:.6f}, "
              f"首动作={d.action_kind}:{d.version_id}")


if __name__ == "__main__":
    main()
