"""独立复核预算检查与信息净值，防止把行为一致错误解释成策略差异。"""
from collections import Counter
from pathlib import Path
from runpy import run_path

import pytest


@pytest.fixture()
def audit(monkeypatch):
    scripts=Path(__file__).resolve().parents[1]/"scripts"
    monkeypatch.syspath_prepend(str(scripts))
    return run_path(str(scripts/"analyze_timing.py"))


def test_event_acceptance_and_tamper_detection(audit):
    v=dict(kind="verify",version_id="b",expected_total=4.,expected_degradation=.5)
    r=dict(kind="recover",version_id="a",expected_total=3.9,expected_degradation=1.)
    e=dict(proposed=v,fallback=r,net_value=.4,immediate_score=4.9,gross_evsi=.7,
           continuation_gap=.05,fee=.25,remaining=0,next_checks=0,
           recovery_sources=["a"],rule="value",accepted=True)
    check=audit["event_ok"]
    check(e,v,4.1,"value")
    check(dict(e,rule="both",accepted=False),r,4.1,"both")
    for bad in (dict(e,net_value=-.1),dict(e,fee=.5),dict(e,accepted=False)):
        with pytest.raises(ValueError):
            check(bad,v,4.1,"value")


def test_paired_topologies_and_units(audit):
    rows={(t,i,p):Counter(total_cost=10+sign*(p=="RD_I"),success=int(p=="RD_I"),
                          harmful_commits=int(p=="RD"))
          for t,sign in zip(audit["TOP"],[2,-2]) for i in range(3) for p in audit["POL"]}
    stats,diffs=audit["summarize"]([rows])
    assert stats[0]["n"]==6
    d=next(x for x in diffs if x["topology"]=="all" and x["contrast"]=="RD_I-RD")
    assert d["J_low"]==d["J_high"]==0
    assert (d["gained"],d["success_pp"],d["harm_per100"])==(6,100,-100)
