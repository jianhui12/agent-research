"""覆盖按种子配对、消融差值、轨迹权限检查。"""
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


audit = run_path(str(Path(__file__).resolve().parents[1]/"scripts"/"analyze_decoupled.py"))


def test_cluster_intervals_keep_run_sizes():
    x = np.array([[1., 5.], [3., 7.], [3., 7.]])
    # 两层内部各自为常数。重抽样必须完整保留层权重。
    lo, hi = audit["intervals"](x, [1,2])
    assert np.allclose(lo, x.mean(0)) and np.allclose(hi, lo)
    with pytest.raises(ValueError):
        audit["intervals"](x, [2])


def test_factorial_differences_do_not_pool_independent_topologies():
    from collections import Counter
    values = {"V":3., "R":2., "VR":8.}
    rows = {(t,i,p):Counter(total_cost=10+values.get(p,0)*sign+i)
            for t,sign in zip(audit["TOP"], [1,-1]) for i in range(2)
            for p in audit["POLICIES"]}
    stats, diffs = audit["summarize"]({77:rows})
    assert stats[0]["harm_pct"] is None
    effect = {(x["topology"],x["contrast"]):x for x in diffs}
    assert effect["fanout","VR-V-R+Z"]["J"] == 3
    assert effect["random_dag","VR-V-R+Z"]["J"] == -3
    assert effect["all","V-Z"]["J_low"] == effect["all","V-Z"]["J_high"] == 0


def test_unauthorized_verify_change_is_detected():
    from collections import Counter
    best = dict(kind="verify", version_id="v1", expected_total=1)
    other = dict(best, version_id="v2")
    d = dict(minimum_cost_plan=best, selected_plan=other, baseline_cost=2,
             parameter=.1, cost_limit=1.1)
    t = dict(topology="fanout", episode=0, policy="risk_joint_recover_only",
             steps=[dict(action_kind="verify",version_id="v2",decision=d,recovery=None)],
             stop_decision={}, targets=[dict(completed=True,correct=True)], stop_reason="stop")
    with pytest.raises(ValueError):
        audit["inspect_trace"](t,Counter(success=1),"R")


def test_delete_whole_cluster_and_count_reversals():
    x = np.array([[-4.,0.,6.],[4.,2.,0.]])
    s = np.array([[1,0,-1],[0,1,0]])
    a = audit["paired_diagnostics"](x,s)
    assert (a["cheaper"],a["tied"],a["costlier"]) == (1,2,3)
    assert (a["gained"],a["lost"]) == (2,1)
    assert (a["leave_one_min"],a["leave_one_max"]) == (.5,2.)
