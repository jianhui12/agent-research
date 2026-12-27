import json
from pathlib import Path
import sys

from dav.evidence_pilot import draw_task


def test_frozen_task_seed_and_crossover():
    _,_,t=draw_task(50000,5,"mid")
    assert t["case"]==50000005 and t["tier"]=="mid" and t["topology"]=="random_dag"


def test_complete_new_panel_without_network(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import hold_commit as hold
    monkeypatch.setattr(hold,"SEED",50000)
    class W:
        def infer(self,prompt,verify,seed):
            return dict(value="pass" if verify else 8,seconds=.1,input=2,output=1,model_s=.01,invalid=0)
        def api(self,path,payload):
            return dict(message=dict(content=json.dumps({k:7 for k in payload["format"]["required"]})),
                        total_duration=10,eval_count=10,prompt_eval_count=20)
    r=hold.fresh(1,W())
    assert r["case"]==50000001 and len(r["answers"])==3 and len(r["panel"])==3
    assert len(r["base"])==5 and r["additional"]>=6
