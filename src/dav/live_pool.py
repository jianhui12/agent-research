"""Two isolated, non-networked Ollama workers, one serial stream of requests."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import re
import subprocess as sp
import time

from .ollama_worker import Worker,gpu_stats
from .tau_worker import Q,G,M,P,DIGEST,EXTRA
from .tau_bank import dump

PAIR={1:(Q,M),0:(G,P)}
CTX={Q:6144,M:4096,G:3072,P:4096}


def placement(single_device=None):
    if single_device is None:
        return PAIR
    if single_device not in (0,1):
        raise ValueError("expected a local device")
    return {single_device:tuple(m for pair in PAIR.values() for m in pair)}


def launch(args,device,tag):
    single = getattr(args,"single_device",None) is not None
    if int(gpu_stats(device).split(",")[0]) < (23000 if single else 13700):
        raise RuntimeError("limited GPU headroom")
    extra=getattr(args,"extra",None)
    run=[args.image,"serve"]
    if extra:
        # An ephemeral combined index. Never add files or links to the original volumes.
        join="""set -eu
        mkdir -p /tmp/joint/blobs /tmp/joint/manifests
        for base in /models /extra;do
            cp -r "$base"/manifests/. /tmp/joint/manifests/
            for file in "$base"/blobs/sha256-*;do
                case "$file" in *.part) continue;; esac
                test -f "$file" || continue
                test -e "/tmp/joint/blobs/${file##*/}" || ln -s "$file" /tmp/joint/blobs/
            done
        done
        export OLLAMA_MODELS=/tmp/joint
        exec timeout --kill-after=10 18900 ollama serve"""
        run=["--mount","type=bind,src="+str(extra.resolve(strict=True))+",dst=/extra,readonly",
             "--entrypoint","/bin/bash",args.image,"-c",join]
    cid = sp.check_output(["docker","run","--rm","-d","--pull=never",
        "--network","none","--read-only","--cap-drop","ALL","--security-opt",
        "no-new-privileges","--gpus","device="+str(device),
        "--user",f"{os.getuid()}:{os.getgid()}","--tmpfs","/tmp:rw,exec,size=512m,mode=1777",
        "--mount","type=volume,src="+args.volume+",dst=/models,volume-subpath=models,readonly",
        "-e","HOME=/tmp","-e","OLLAMA_MODELS=/models","-e","OLLAMA_NO_CLOUD=1",
        "-e","OLLAMA_NUM_PARALLEL=1","-e","OLLAMA_MAX_LOADED_MODELS="+("4" if single else "2"),"-e","OLLAMA_HOST=127.0.0.1:11434",
        "--label","experiment=dav-live-"+tag,*run],text=True).strip()
    if not re.fullmatch("[a-f0-9]{64}",cid):
        raise RuntimeError("bad worker id")
    return cid


def request(model,messages,seed,limit,fmt=None):
    out=dict(model=model,stream=False,keep_alive="30m",messages=messages,
             options=dict(temperature=0,seed=seed,num_predict=limit,num_ctx=CTX[model]))
    if model==Q:
        out["think"]=False
    if fmt:
        out["format"]=fmt
    return out


def start(a):
    a.pool.mkdir(exist_ok=False)
    tag=os.urandom(10).hex()
    meta=dict(start=time.time(),tag=tag,workers={},models={},image=a.image)
    meta["single_device"]=getattr(a,"single_device",None)
    info=a.pool/"pool.json"
    dump(info,meta)
    try:
        for device,models in placement(meta["single_device"]).items():
            cid=launch(a,device,tag)
            meta["workers"][device]=cid
            dump(info,meta)
            w=Worker(cid)
            for _ in range(50):
                try:
                    tags={x["name"]:x["digest"].split(":")[-1] for x in w.api("/api/tags")["models"]}
                    break
                except (sp.CalledProcessError,ConnectionError):
                    time.sleep(.4)
            else:
                raise RuntimeError("offline listener")
            for model in models:
                assert tags[model]=={**DIGEST,**EXTRA}[model]
                warm=request(model,[dict(role="user",content="Respond OK")],12,6)
                w.api("/api/chat",warm)
                meta["models"][model]=tags[model]
                print("warm",model,round(time.time()-meta["start"]),flush=True)
            live={x["name"]:x["size_vram"] for x in w.api("/api/ps")["models"]}
            assert all(live.get(k,0)>0 for k in models)
            meta[str(device)]=live
        meta["ready"]=time.time()
        dump(info,meta)
        print("READY",meta["ready"]-meta["start"])
    except Exception:
        close(a.pool)
        raise


def clients(pool,stop=False):
    meta=json.loads((pool/"pool.json").read_text())
    if not stop:
        assert meta["ready"] and time.time()-meta["start"]<18200
        assert meta["models"]=={**DIGEST,**EXTRA}
    workers={}
    for d,cid in meta["workers"].items():
        assert re.fullmatch("[a-f0-9]{64}",cid)
        r=sp.run(["docker","inspect","--format",'{{index .Config.Labels "experiment"}}',cid],
                 text=True,capture_output=True)
        if stop and r.returncode:
            continue
        assert r.stdout.strip()=="dav-live-"+meta["tag"]
        if stop:
            sp.run(["docker","stop","-t","5",cid],check=True,timeout=20,stdout=sp.DEVNULL)
        else:
            for model in placement(meta.get("single_device"))[int(d)]:
                workers[model]=Worker(cid)
    return workers


def close(pool):
    clients(pool,True)
    meta=json.loads((pool/"pool.json").read_text())
    report=dict(stop=time.time(),gpu_seconds=len(placement(meta.get("single_device")))*(time.time()-meta["start"]))
    dump(pool/"closed.json",report)
    print(report)


if __name__=="__main__":
    p=ArgumentParser()
    p.add_argument("--pool",type=Path,required=True)
    p.add_argument("--extra",type=Path)
    p.add_argument("--volume",default="ollama")
    p.add_argument("--image")
    p.add_argument("--single-device",type=int,choices=(0,1))
    p.add_argument("--stop",action="store_true")
    a=p.parse_args()
    if a.stop:
        close(a.pool)
    else:
        assert a.image and a.extra
        start(a)
