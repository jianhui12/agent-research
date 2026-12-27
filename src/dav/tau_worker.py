"""Pinned local reviewers. Warm and verify simultaneous residency."""
from .ollama_worker import Worker, gpu_stats
from contextlib import contextmanager
from http.client import HTTPResponse
from io import BytesIO
import json
import os
import re
import subprocess as sp
import time


P="phi4-mini:3.8b"
M="mistral:7b"
Q="qwen3:8b"
G="gemma2:9b"
DIGEST={Q:"500a1f067a9f782620b40bee6f7b0c89e17ae61f686b92c24933e4ca4b2b8b41",
        G:"ff02c3702f322b9e075e9568332d96c0a7028002f1a5a056e0a6784320a4db0b"}


EXTRA={P:"78fad5d182a7c33065e153a5f8ba210754207ba9d91973f57dffa7f487363753",
       M:"6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf"}


def infer(w,model,slot,seed,review=False):
    t=time.monotonic()
    fmt=dict(type="object",properties=dict(choice=dict(type="integer",enum=list(range(slot["n"])))),
             required=["choice"],additionalProperties=False)
    prefix="Independently audit the intended tool action. " if review else "Act as the service agent. "
    req=dict(model=model,stream=False,keep_alive="15m",
             messages=[dict(role="user",content=prefix+slot["prompt"])],format=fmt,
             options=dict(temperature=0.15,top_p=.9,seed=seed,num_predict=22,num_ctx=2048))
    if model==Q:
        req["think"]=False
    raw=w.api("/api/chat",req)
    try:
        v=json.loads(raw["message"]["content"])["choice"]
        if type(v)!=int or v not in range(slot["n"]):
            v=None
    except (ValueError,TypeError,KeyError):
        v=None
    return dict(value=v,seed=seed,model=model,cost=time.monotonic()-t,
                load=raw.get("load_duration",0)/1e9,tokens=raw.get("prompt_eval_count",0),
                output=raw.get("eval_count",0))


@contextmanager
def worker(args, m):
    start = time.monotonic()
    m["gpu_before"] = gpu_stats(args.gpu)
    if int(m["gpu_before"].split(",")[0]) < (21000 if getattr(args,"extra",None) else 14800):
        raise RuntimeError("insufficient GPU headroom")
    extra=getattr(args,"extra",None)
    expected=dict(DIGEST)
    run=[args.image,"serve"]
    if extra:
        expected.update(EXTRA)
        if getattr(args,"only_new",False):
            expected=EXTRA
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
        exec ollama serve"""
        run=["--mount","type=bind,src="+str(extra.resolve(strict=True))+",dst=/extra,readonly",
             "--entrypoint","/bin/bash",args.image,"-c",join]
    cid = sp.check_output(["docker","run","--rm","-d","--pull=never",
        "--network","none","--read-only","--cap-drop","ALL","--security-opt",
        "no-new-privileges","--gpus","device="+str(args.gpu),
        "--user",f"{os.getuid()}:{os.getgid()}","--tmpfs","/tmp:rw,exec,size=512m,mode=1777",
        "--mount","type=volume,src="+args.volume+",dst=/models,volume-subpath=models,readonly",
        "-e","HOME=/tmp","-e","OLLAMA_MODELS=/models","-e","OLLAMA_NO_CLOUD=1",
        "-e","OLLAMA_NUM_PARALLEL=1","-e","OLLAMA_MAX_LOADED_MODELS=4","-e","OLLAMA_HOST=127.0.0.1:11434",
        "--label","experiment=dav-real-"+str(os.getpid()),*run],text=True).strip()
    if not re.fullmatch("[a-f0-9]{64}",cid):
        raise RuntimeError("bad worker id")
    m["worker"]=cid
    try:
        w=Worker(cid)
        for _ in range(40):
            try:
                m["ollama"]=w.api("/api/version")["version"]
                break
            except (sp.CalledProcessError,ConnectionError):
                time.sleep(.25)
        else:
            raise RuntimeError("worker did not start")
        m["ready_s"]=time.monotonic()-start
        tags=w.api("/api/tags")["models"]
        m["models"]={}
        for name,digest in expected.items():
            tag=next(t for t in tags if t["name"]==name)
            if tag["digest"].split(":")[-1]!=digest:
                raise RuntimeError("model revision mismatch")
            warm=infer(w,name,dict(prompt="Pick choice 1",n=2),19)
            m["models"][name]=dict(digest=digest,warm=warm)
            if warm["value"] is None:
                raise RuntimeError("format")
        ps={t["name"]:t["size_vram"] for t in w.api("/api/ps")["models"]}
        if not all(ps.get(k,0)>0 for k in expected):
            raise RuntimeError("not co-resident")
        m["vram"]=ps
        m["gpu_loaded"]=gpu_stats(args.gpu)
        m["startup_s"]=time.monotonic()-start
        yield w
    except Exception:
        print(sp.run(["docker","logs","--tail","10",cid],capture_output=True,text=True).stderr[-1600:])
        raise
    finally:
        # Stop exactly the worker created above, never an existing model service.
        sp.run(["docker","stop","-t","6",cid],check=True,stdout=sp.DEVNULL,timeout=25)
        m["gpu_after"]=gpu_stats(args.gpu)
