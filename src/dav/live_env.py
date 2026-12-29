"""Use the pinned benchmark's task objects, user rules, tools and end-state scoring."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from types import ModuleType
import json
import subprocess
import sys

from .tau_tasks import PIN,seed,writes

SEED=11027


def load(root):
    def git(*argv):
        return subprocess.check_output(["git","-C",root,*argv],text=True).strip()
    if git("rev-parse","HEAD")!=PIN or git("status","--porcelain"):
        raise RuntimeError("need a clean pinned tau-bench checkout")
    sys.path.insert(0,str(root.resolve()))
    # Only the transport is replaced. Fail rather than call a remote model.
    def offline(*a,**kw):
        raise RuntimeError("cloud calls disabled")
    module=ModuleType("litellm")
    module.completion=offline
    sys.modules["litellm"]=module
    from tau_bench.envs.retail.tasks_train import TASKS_TRAIN
    from tau_bench.envs.retail.tasks_dev import TASKS_DEV
    from tau_bench.envs.retail.tasks_test import TASKS_TEST
    from tau_bench.envs.airline.tasks_test import TASKS
    return {"retail/train":TASKS_TRAIN,"retail/dev":TASKS_DEV,"retail/test":TASKS_TEST,
            "airline/test":TASKS}


def splits(root):
    catalog=load(root)
    used=set()
    for domain in ("retail","airline"):
        rows=json.loads((root/"historical_trajectories"/("gpt-4o-"+domain+".json")).read_text())
        used.update((domain,r["info"]["task"]["user_id"]) for r in rows if writes(r["traj"]))
    reserved={(k.split("/")[0],t.user_id) for k,ts in catalog.items() if k!="retail/train" for t in ts}

    def take(k,n):
        domain,part=k.split("/")
        by=defaultdict(list)
        for i,t in enumerate(catalog[k]):
            user=(domain,t.user_id)
            if user in used or (part=="train" and user in reserved):
                continue
            by[user].append(i)
        out=[]
        for u in sorted(by,key=lambda u:seed(SEED,k,u))[:n]:
            idx=min(by[u],key=lambda i:seed(SEED,k,i))
            used.add(u)
            out.append(dict(domain=domain,split=part,index=idx,
                            group=sha256(str(u).encode()).hexdigest()[:16],id=f"{domain}/{part}/{idx}"))
        return out
    smoke=take("retail/train",2)
    train=take("retail/train",12)
    hold=take("retail/test",3)+take("airline/test",3)
    hold+=take("retail/dev",16-len(hold))
    hold+=take("retail/train",16-len(hold))
    assert len({o["group"] for o in smoke+train+hold})==30
    return dict(smoke=smoke,dev=train,hold=sorted(hold,key=lambda t:seed(SEED,t["id"])))


def environment(t,call):
    from tau_bench.envs import get_env
    from tau_bench.envs.user import LLMUserSimulationEnv
    from .tau_worker import G,M
    if t["split"] in ("choice44","extra44","fresh45","proof46","lattice47","field48","closure49"):
        if t["split"]=="closure49":
            from .lattice_close import labels
        elif t["split"]=="field48":
            from .lattice_field import labels
        elif t["split"]=="lattice47":
            from .lattice_panel import labels
        elif t["split"]=="proof46":
            from .choice_proof import labels
        elif t["split"]=="fresh45":
            from .choice_fresh import labels
        elif t["split"]=="extra44":
            from .choice_extra import labels
        else:
            from .choice_panel import labels
        if labels(Path("results/external_tau_59a200c"))[t["index"]]["second"]:
            G=M

    class LocalUser(LLMUserSimulationEnv):
        def __init__(self):
            self.total_cost=0.
            self.model=G
            self.provider="local"

        def generate_next_message(self,messages):
            text=call("user",G,messages,100,None)
            self.messages.append({"role":"assistant","content":text})
            return text

    if t["split"] in ("pre41","rev41","pre42","pre43","choice44","extra44","fresh45","proof46","lattice47","field48","closure49"):
        if t["split"]=="closure49":
            from .lattice_close import tasks, database
        elif t["split"]=="field48":
            from .lattice_field import tasks, database
        elif t["split"]=="lattice47":
            from .lattice_panel import tasks, database
        elif t["split"]=="proof46":
            from .choice_proof import tasks, database
        elif t["split"]=="fresh45":
            from .choice_fresh import tasks, database
        elif t["split"]=="extra44":
            from .choice_extra import tasks, database
        elif t["split"]=="choice44":
            from .choice_panel import tasks
        elif t["split"]=="pre43":
            from .pre_final import tasks
        elif t["split"]=="pre42":
            from .pre_next import tasks
        elif t["split"]=="rev41":
            from .pre_revision import tasks
        else:
            from .pre_panel import tasks
        if t["domain"] != "retail" or t["id"] != f"retail/{t['split']}/{t['index']}":
            raise ValueError("invalid independent task")
        env = get_env("retail","human",G,"train",task_index=0)
        if t["split"] in ("extra44","fresh45","proof46","lattice47","field48","closure49"):
            env.data_load_func=lambda: database(Path("results/external_tau_59a200c"))
            env.data=env.data_load_func()
        env.tasks = tasks(Path("results/external_tau_59a200c"))
        env.task_index = t["index"]
        env.task = env.tasks[env.task_index]
        from .op_sample import group
        if env.task_index < 0 or group(env.task.user_id) != t["group"]:
            raise ValueError("invalid independent account")
    else:
        env=get_env(t["domain"],"human",G,t["split"],task_index=t["index"])
    env.user=LocalUser()
    return env
