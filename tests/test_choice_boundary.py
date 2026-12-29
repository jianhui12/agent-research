"""仅对已观察历史求局部替代估值。"""
import pytest
from dav.choice_boundary import action, first, sensitivity
from dav.choice_value import choose


def test_no_exposure_is_not_a_flip():
    assert not sensitivity(dict(hist=[],trace=[]))
    a=dict(hist=[("customer","hello")],trace=[])
    assert first(a,a)=="identical"
    b=dict(hist=a["hist"]+[("agent",{})],trace=[])
    assert first(a,b)=="length"


def test_logging_different_questions_not_just_modes():
    args=(4,[dict(kind="field",fields=1,groups=[0,0,1,1]),
             dict(kind="field",fields=1,groups=[0,1,0,1])],6,11.)
    d=choose(*args)
    assert action(d)==("field",0)
    assert d==choose(*args,renew_weight=.72,contamination=.25)
    assert d["values"]!=choose(*args,renew_weight=0.)["values"]
    assert action(d)!=action(dict(d,index_q=1))


def test_repair_has_no_budget_at_three_slots():
    assert choose(1,[],3,8.,ready=True)==choose(1,[],3,8.,ready=True,renew_weight=0.)
    assert choose(1,[],4,8.,ready=True)["values"]!=choose(
        1,[],4,8.,ready=True,renew_weight=0.)["values"]


@pytest.mark.parametrize("kw",[dict(renew_weight=1.01),dict(contamination=-.1)])
def test_mixture_parameters(kw):
    with pytest.raises(ValueError):
        choose(1,[],3,8.,ready=True,**kw)


def test_same_history_different_disclosure():
    def e(mode):
        return dict(hist=[("customer","hello"),("agent",mode)],
                    trace=[dict(kind="decision44",index=1,action=mode)])
    assert first(e("fast"),e("offer"))=="offer_to_fast"


@pytest.mark.parametrize("fresh",[False,True])
def test_replay_public_path_at_recorded_clock(fresh):
    from dav.intent_probe import prefix
    from dav.tx_policy import build
    h=prefix()
    h[0]=("customer",h[0][1]+" My email is test@example.invalid.")
    p=build("v45" if fresh else "v44",[],"",None)
    p.limit=10
    p.audit_candidates=True
    for i in range(1,len(h),2):
        assert ("agent",p.run(h[:i],lambda:16.))==h[i]
    a=p.run(h,lambda:8.)
    assert p.ticket
    e=dict(hist=h+[("agent",a),("customer","###STOP###")],trace=p.trace,limit=10)
    rows=sensitivity(e,fresh)
    assert rows["reproduced"]==1 and rows["no_repair_values"]==1
    if fresh:
        assert rows["no_retry_values"]==1
