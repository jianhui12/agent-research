from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal149 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_149():
    t=task('d1',3)
    v='v149'
    names=['v141',v,'all149','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    rows=[[4,"E","open","red","LIME"],[9,"E","open","red","LINX"]]
    assert policy.suffix(rows[0])==1305 and policy.suffix(rows[1])==1424
    assert policy.verify(rows,lambda *_:1424)==9
    assert policy.verify(rows[::-1],lambda *_:1305)==4
    assert policy.verify(rows,lambda *_:1) is None
    assert policy.resolve(rows,lambda r,t:9 if r=="a" else 1305,9)==4
