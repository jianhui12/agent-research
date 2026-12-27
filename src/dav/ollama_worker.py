"""Dedicated offline Ollama worker with a read-only model cache."""
from contextlib import contextmanager
from http.client import HTTPResponse
from io import BytesIO
import json
import os
import re
import subprocess as sp
import time

MODEL = "qwen3:8b"
SCHEMAS = {
    "verify": ("verdict", {"type": "string", "enum": ["PASS", "FAIL"]}),
    "generate": ("result", {"type": "integer"}),
}

# No host port, network or shell interpolation of the prompt. One HTTP
# request via stdin inside our own short-lived worker. Account for IPC time.
BRIDGE = r"""
set -eu
export LC_ALL=C
data=$(cat)
exec 3<>/dev/tcp/127.0.0.1/11434
printf '%s %s HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s' "$1" "$2" "${#data}" "$data" >&3
cat <&3
"""


class Buffer:
    def __init__(self, data):
        self.data = data

    def makefile(self, *args):
        return BytesIO(self.data)


def decode(content, verify):
    try:
        obj = json.loads(content)
        value = obj["verdict" if verify else "result"]
        if verify and value in ("PASS", "FAIL"):
            return value.lower()
        if not verify and type(value) is int and abs(value) < 10**16:
            return value
    except (KeyError, TypeError, ValueError):
        pass
    return None


class Worker:
    def __init__(self, cid):
        self.cid = cid

    def api(self, path, payload=None, timeout=240):
        raw = sp.run(["docker", "exec", "-i", self.cid, "/bin/bash", "-c", BRIDGE,
                      "dav", "GET" if payload is None else "POST", path],
                     input=json.dumps(payload).encode() if payload is not None else b"",
                     capture_output=True, check=True, timeout=timeout).stdout
        r = HTTPResponse(Buffer(raw))
        r.begin()
        data = json.loads(r.read())
        if r.status != 200:
            raise RuntimeError(data.get("error", str(r.status)))
        return data

    def infer(self, prompt, verify, seed):
        name, spec = SCHEMAS["verify" if verify else "generate"]
        fmt = dict(type="object", properties={name:spec}, required=[name],
                   additionalProperties=False)
        t = time.monotonic()
        req = dict(model=MODEL, stream=False, think=False, keep_alive="5m",
                   messages=[dict(role="user", content=prompt)], format=fmt,
                   options=dict(temperature=0.0 if verify else 0.45,
                                top_p=0.9, seed=seed, num_predict=40, num_ctx=1024))
        raw = self.api("/api/chat", req)
        content = raw["message"]["content"]
        val = decode(content, verify)
        return dict(value=val, raw=content, invalid=int(val is None),
                    seconds=time.monotonic()-t, done=raw.get("done_reason"),
                    input=raw.get("prompt_eval_count",0), output=raw.get("eval_count",0),
                    model_s=raw["total_duration"]/1e9, load_s=raw.get("load_duration",0)/1e9)


def gpu_stats(gpu):
    return sp.check_output(["nvidia-smi", "-i", str(gpu),
        "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True).strip()


@contextmanager
def worker(args, m):
    start = time.monotonic()
    m["gpu_before"] = gpu_stats(args.gpu)
    if int(m["gpu_before"].split(",")[0]) < 9500:
        raise RuntimeError("insufficient GPU headroom")
    cid = sp.check_output(["docker","run","--rm","-d","--pull=never",
        "--network","none","--read-only","--cap-drop","ALL","--security-opt",
        "no-new-privileges","--gpus","device="+str(args.gpu),
        "--user",f"{os.getuid()}:{os.getgid()}","--tmpfs","/tmp:rw,exec,size=512m,mode=1777",
        "--mount","type=volume,src="+args.volume+",dst=/models,volume-subpath=models,readonly",
        "-e","HOME=/tmp","-e","OLLAMA_MODELS=/models","-e","OLLAMA_NO_CLOUD=1",
        "-e","OLLAMA_NUM_PARALLEL=1","-e","OLLAMA_HOST=127.0.0.1:11434",
        "--label","experiment=dav-real-"+str(os.getpid()),args.image,"serve"],text=True).strip()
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
        meta=next(t for t in tags if t["name"]==MODEL)
        m["digest"]=meta["digest"]
        m["details"]=meta["details"]
        if meta["digest"].split(":")[-1]!=args.digest:
            raise RuntimeError("model revision mismatch")
        m["warmup"]=w.infer("What is 2 + 3? Return JSON with integer result.",False,13)
        model=next(t for t in w.api("/api/ps")["models"] if t["name"]==MODEL)
        m["gpu_bytes"]=model["size_vram"]
        if model["size_vram"]<=0 or m["warmup"]["value"] is None:
            raise RuntimeError("GPU or structured output unavailable")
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
