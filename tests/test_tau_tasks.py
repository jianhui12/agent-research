from dav.tau_tasks import prepare, actions, menu, grade
from dav.tau_bank import alternatives


def test_prompt_and_archive():
    traj=[dict(role="user",content="I made a mistake."),
          dict(role="assistant",tool_calls=[dict(function=dict(name="cancel_pending_order",
               arguments='{"reason":"ordered by mistake"}'))]),dict(role="user",content="FUTURE")]
    s,p=prepare("retail",1,traj)
    assert len(s)==2 and "FUTURE" not in str(s)
    assert actions(p)[0][1]["reason"]=="ordered by mistake"
    assert not actions(p,[0,1])


def test_pair_unlock():
    rs={"other":[dict(value=1),dict(value=1)]}
    assert len(list(alternatives([0,0],rs,2)))==4
    assert [1,1] not in list(alternatives([0,0],rs,1))
    assert grade(({},{}),({},False,[]))["y"]==0
