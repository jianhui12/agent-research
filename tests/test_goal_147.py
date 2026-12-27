from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal147 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_147():
    t=task('d1',3)
    v='v147'
    names=['v141',v,'all147','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    q=dict(p,prior=[.9],later=[.2]*6)
    assert policy.trigger(z,q)
    assert not policy.trigger(z,dict(p,prior=[.2]*6,later=[.9]))
    assert not policy.trigger(z,dict(p,prior=[0],later=[.2]))
    assert policy.trigger(replace(z,alarm=True),p)
