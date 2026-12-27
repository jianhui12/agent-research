from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal145 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_145():
    t=task('d1',3)
    v='v145'
    names=['v141',v,'all145','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    rows=[[5,"E","open","red","LAVA"],[7,"E","open","red","LENS"]]
    asked=[]
    def ask(role,text):
        asked.append(role)
        return 5 if role=="a" else 1
    assert policy.resolve(rows,ask,None)==7 and asked==["a","blind"]
    asked.clear()
    assert policy.resolve(rows[:1],ask,5)==5 and asked==["a"]
