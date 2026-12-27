from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal146 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_146():
    t=task('d1',3)
    v='v146'
    names=['v141',v,'all146','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    rows=[[1,"E","open","red","LAVA"],[2,"E","open","red","LAMP"],
          [3,"E","open","red","LUNA"],[4,"E","open","blue","ABCD"]]
    assert policy.fuse(rows,[3,4,1])==1
    assert policy.fuse(rows,[1,2,3])==1
    assert policy.fuse(rows,[3,None,4])==3
    assert policy.fuse(rows,[4,None,None])==4
