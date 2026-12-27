from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal148 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_148():
    t=task('d1',3)
    v='v148'
    names=['v141',v,'all148','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    rows=[[2,"E","open","red","LOFT"],[5,"E","open","red","LAVA"],
          [6,"E","open","red","LAMP"],[8,"W","open","gold","AA"]]
    assert policy.shortlist(rows)==rows[1:3]
    assert policy.resolve(rows,lambda r,t:2 if r=="a" else 1,2)==6
    assert policy.resolve(rows[:2],lambda r,t:2 if r=="a" else 1,2)==5
