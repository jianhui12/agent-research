import json
from dav.commit_bank import step, key, requests
from dav.evidence_pilot import episode


class Backend:
    def infer(self,prompt,verify,seed):
        return dict(value="fail" if verify else 6,seconds=0.,input=1,output=1,
                    invalid=0,model_s=0.,raw="fixture")
    def api(self,path,payload):
        return dict(message=dict(content=json.dumps({k:7 for k in payload["format"]["required"]})),
                    total_duration=10,eval_count=10,prompt_eval_count=20)


def test_requests_are_blind_and_reuse_identical_calls():
    w=Backend()
    r=episode("smoke",0,w)
    del r["diagnostics"],r["arms"]
    leaves=requests(r,w)
    for node,p in leaves.items():
        reads=p["requests"]
        assert reads["q"]["reused"] and reads["r"]["reused"]
        assert p["old"]==6 and reads["a"]["value"]==reads["b"]["value"]==7
        assert len({x["seed"] for x in reads.values()})==4
        assert reads["q"]["seed"]==key(r["case"],"verify",node,1)


def test_prompt_does_not_reveal_answer():
    w=Backend()
    for mode in ("a","b"):
        text=step(w,mode,234,3,31,54)["prompt"]
        assert "733" not in text and "702" not in text
