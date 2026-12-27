from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal150 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_150():
    t=task('d1',3)
    v='v150'
    names=['v141',v,'all150','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    q=dict(p,prior=[.07],later=[],tool=0.,tool_future=0.)
    assert policy.trigger(z,q) and not q["flip"]
    x=dict(q,tool=.2,tool_future=.2)
    assert not policy.trigger(z,x) and x["flip"]
    assert policy.trigger(replace(z,alarm=True),x)
    assert abs(x["fee"]-1.8)<1e-8
