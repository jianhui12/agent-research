from dav.source_bank import build, task, structure
import json


class Fixed:
    def infer(self,text,verify,seed):
        return dict(value="fail" if verify else 6,input=2,output=1,seconds=.1,model_s=.05,invalid=0)

    def api(self,path,payload):
        return dict(message=dict(content=json.dumps({"product":6,"result":7})),
                    total_duration=100,prompt_eval_count=4,eval_count=3)


def test_all_distinct_reachable_inputs_and_no_truth_parent():
    for i in (0,1):
        r=build((i,None),Fixed(),"extra")
        assert len(r["table"][0])==1 and r["online_new"]==7
        for choices in r["table"][1:]:
            assert [z["x"] for z in choices]==[6,7]
            assert len({z["seed"] for z in choices})==1
            assert len({z["prompt"] for z in choices})==2
        assert r["additional"]==13+4


def test_parents_and_new_strata():
    assert structure(task("dev",0)[0])==[None,0,0,0,1,2,3]
    assert structure(task("dev",1)[0])==[None,0,1,2,3,3,3]
    assert sum(task("extra",i)[2]["tier"]=="mid" for i in range(32))==4
