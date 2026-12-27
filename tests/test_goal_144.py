from pathlib import Path
import runpy
from dataclasses import replace
from dav import goal144 as policy
from dav.impact_engine import Node
from dav.goal_tasks import task

common=runpy.run_path(str(Path(__file__).with_name('test_goal_142.py')))


def test_goal_144():
    t=task('d1',3)
    v='v144'
    names=['v141',v,'all144','symbolic']
    r=common['execute'](t,None,names,[v],common['Dry'],False)
    assert r['arms'][v]['calls']<=21 and r['arms']['symbolic']['success']
    z=Node(2,False,False,3,1,5,1,1,0,1.,1.,0,1,False,2)
    p=dict(rest=[.8,.6],tool=.2,tool_future=.2,exposed=[.6])
    rows=[[9,"E","open","red","A"],[8,"E","open","gold","Z"],[7,"E","open","gold","B"]]
    seen=[]
    def ask(role,text):
        seen.append(text)
        return 9 if role=="a" else 1
    assert policy.resolve(rows,ask,8)==7
    assert "gold" not in seen[1] and "1 B" in seen[1]
    assert policy.blind(rows,lambda *_:0) is None
    assert policy.blind(rows,lambda *_:2)==8
    from dav.goal_tasks import Pay
    b=Pay(t,common["Dry"],{})
    b.get(0,[],"a","test")
    assert b.loader_s>=0 and b.stats()["loader_s"]==b.loader_s
