"""CPU timing on matched solver inputs, stopping before any outcome is run."""
from dataclasses import replace
from importlib import import_module
import argparse
import json
import os
from time import process_time_ns,perf_counter_ns
import numpy as np
from dav.benchmark import iter_episode_tasks
from dav.coupled_terminal import Endgame
from dav.scenarios import ScenarioConfig,make_scenario
from dav.simulator import SyntheticSimulator


def capture(task,weights):
    _,sc,top,_,seed,planner,graph,_,_,samples,_=task
    s,c=make_scenario(top,sc,graph_seed=graph)
    if weights:
        c=replace(c,targets=tuple(replace(t,error_loss=w) for t,w in zip(c.targets,weights)))
    class Ready(Exception):
        pass
    class Probe(Endgame):
        @staticmethod
        def solver(law,t):
            raise Ready(law,t)
    sim=SyntheticSimulator(c,initial_posterior_samples=samples)
    p=Probe(c,32*len(s.graph.logical_nodes))
    if hasattr(p,"bind_planner_seed"):
        p.bind_planner_seed(planner)
    try:
        sim.run(s,p,seed=seed)
    except Ready as info:
        return info.args
    raise AssertionError("missing frozen proposal")


def measure(law,t,solvers,repeat,truth):
    keys=list(solvers)
    times={i:[] for i in keys}
    wall={i:[] for i in keys}
    pass_cpu={i:[] for i in keys}
    pass_wall={i:[] for i in keys}
    admit={i:[] for i in keys}
    for r in range(-1,repeat):
        j=r%len(keys)
        for i in keys[j:]+keys[:j]:
            fn=solvers[i]
            begin=perf_counter_ns()
            start=process_time_ns()
            result=fn(law,t)
            dt=process_time_ns()-start
            dw=perf_counter_ns()-begin
            assert result["lo"]-1e-8<=truth<=result["hi"]+1e-8
            ok=int(result["hi"]<=.05+1e-10)
            if ok:
                assert truth<=.05+1e-9
            if r>=0:
                times[i].append(dt)
                wall[i].append(dw)
                admit[i].append(ok)
                pass_cpu[i].append(ok*int(dt<=10**6))
                pass_wall[i].append(ok*int(dw<=10**6))
    return {i:dict(cpu=times[i],wall=wall[i],admit=admit[i],
                   pass_cpu=pass_cpu[i],pass_wall=pass_wall[i]) for i in keys}


def run(root,repeat):
    methods={n:import_module("dav.pair_v09"+str(n)).ARMS["v"+str(n)].solver for n in range(58,68)}
    for profile in ("","_weighted"):
        for seed in (61,62):
            base=root+profile+str(seed)
            m=json.load(open(base+".manifest.json"))
            assert m["status"]=="complete" and m["revision"]==58 and m["seed"]==seed
            rows={(r["topology"],r["episode"]):r for r in map(json.loads,open(base+".jsonl"))}
            params={k:m[k] for k in ("episodes","seed","topologies","rollouts","posterior_samples")}
            tasks=iter_episode_tasks(scenarios={k:ScenarioConfig(**v) for k,v in m["scenarios"].items()},
                  policies=["risk_joint_zero"],trace=True,**params)
            for task in tasks:
                r=rows[task[2],task[3]]
                a=r["arms"]
                z=next((t for t in a["v58"]["trace"] if t.get("offers")),None)
                if not z or z["delta_w"]>1e-10 or z["delta_j"]>.25+1e-10:
                    continue
                assert task[4:7]==tuple(r[k] for k in ("environment_seed","planner_seed","graph_seed"))
                law,t=capture(task,r.get("weights"))
                for group,key in [(t.b,"base_plan"),(t.a,"alt_plan")]:
                    assert [law.sources[i] for i in group]==z[key]
                assert np.allclose([t.cost,t.width,t.p,t.q],
                                   [z[k] for k in ("delta_j","delta_w","prob0","prob1")],atol=1e-10,rtol=0)
                result=measure(law,t,methods,repeat,z["hi"])
                yield dict(profile=profile,seed=seed,top=r["topology"],episode=r["episode"],
                           beneficial=int(a["force"]["j"]<a["anchor"]["j"]),
                           loss=a["force"]["failed"]-a["anchor"]["failed"],measure=result)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("reference",help="prefix through _dev for the exact four-arm reference")
    p.add_argument("--repeat",type=int,default=20)
    x=p.parse_args()
    print(json.dumps(dict(pid=os.getpid(),repeat=x.repeat)))
    for row in run(x.reference,x.repeat):
        print(json.dumps(row))
