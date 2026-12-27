from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal151 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_151():
    t=task('d1',3)
    v='v151'
    names=['v141',v,'all151','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    rows=[[1,"E","open","red","LAVA"],[2,"E","open","red","LOFT"]]
    r=dict(raw={"k":dict(role="tool",i=0,value=rows)},old=[1],meta=[{"peers":2}])
    assert policy.certificates(t,r)=={0}
    assert not policy.trigger(z,dict(p,certified=True))
    r["old"]=[2]
    assert not policy.certificates(t,r)
    rows[1][-1]="LARK"
    assert not policy.certificates(t,r)
    assert policy.trigger(z,dict(p,certified=False,prior=[.8],later=[.6]))
