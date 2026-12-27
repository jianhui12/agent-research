from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal143 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_143():
    t=task('d1',3)
    v='v143'
    names=['v141',v,'all143','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    rows=[[1,"E","open","red","A"],[2,"E","open","gold","Z"]]
    seen=[]
    def ask(role,text):
        seen.append(role)
        return len(seen)
    assert policy.resolve(rows,ask,1)==2 and seen==["a","check"]
    assert policy.resolve(rows,lambda role,text:2,1)==2
