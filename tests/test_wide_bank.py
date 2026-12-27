from dav.wide_bank import task, signals, build, product, BATCH
import json


class Fixed:
    def infer(self,text,verify,seed):
        val=17 if "Independently add" in text else 6
        return dict(value=val,input=2,output=1,raw=json.dumps({"result":val}),seconds=.1,model_s=.05,invalid=0)

    def api(self,path,payload):
        return dict(message=dict(content=json.dumps({"product":99,"result":7})),
                    total_duration=100,prompt_eval_count=4,eval_count=3)


def test_graph_size_and_strata():
    for name,(_,size) in BATCH.items():
        for i in range(size):
            t=task(name,i)
            assert t["n"] in (10,13,16,19)
            assert len(t["leaves"])==(6 if i%2 else 3)
            assert all(p<j for j,p in enumerate(t["parent"]) if j)
    assert sum(task("hold",i)["n"] for i in range(64))==1120


def test_blind_add_and_parent_keys():
    r=build(0,Fixed(),"d1")
    assert r["online_new"]==10
    assert {z["x"] for z in r["table"] if z["role"]=="a" and z["i"]==1}=={6,7,17}
    assert sum(z["role"]=="add" for z in r["table"])==10
    assert all("result" in z["prompt"] for z in r["table"])
    assert len({(z["i"],z["role"],z["x"]) for z in r["table"]})==r["additional"]


def test_weak_residues_can_miss_offsets():
    assert signals(100,132,30)==(False,True,True)
    assert signals(100,130,30)==(False,False,False)
    assert not any(signals(100,320,130))
    assert product({"raw":"{"}) is None
