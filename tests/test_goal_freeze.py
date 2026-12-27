from pathlib import Path
import json
import runpy
from dav.goal_tasks import task


def test_confirmation_controls_and_budget():
    root=Path(__file__).parents[1]
    names=json.loads((root/"docs/goal_freeze.json").read_text())["variants"]
    assert names[0]=="v151"
    script=runpy.run_path(str(root/"scripts/run_goal.py"))
    all_names=["v141","symbolic"]+names+["all"+n[1:] for n in names]
    r=script["execute"](task("livecheck",0),None,all_names,names,script["Dry"],True)
    assert set(r["raw"])=={"v141","v151","all151"}
    assert set(r["arms"])==set(all_names)
    assert r["arms"]["symbolic"]["errors"]==0
    for k in all_names:
        assert r["arms"][k]["calls"]<=21
