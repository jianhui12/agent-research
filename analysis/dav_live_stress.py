"""Exploratory only. Whole-sample resource sensitivity after opening h11."""
from pathlib import Path
import json
import numpy as np
from dav.live_budget import count_at, SEED

d=Path("results/dav_live_h11")
rows=list(map(json.loads,(d/"panel.jsonl").read_text().splitlines()))
arms=json.loads((d/"manifest.json").read_text())["arms"]
assert len(rows)==16
order=np.argsort(np.random.default_rng(SEED).random((2048,16)),axis=1)
out={}
for a in arms:
    t,y,k=[np.array([r["arms"][a][key] for r in rows]) for key in ("s","y","review")]
    assert t.min()>=0 and k.min()>=0
    levels=[count_at(t,y,k,order,b,c).mean() for b,c in ((112,12),(168,18),(224,24))]
    assert levels[-1]==sum(y)
    # Exact integral for a uniform cap on [0,224] and a uniform integer cap in 0..24.
    time_left=np.maximum(0,224-np.cumsum(t[order],axis=1))/224
    calls_left=np.maximum(0,25-np.cumsum(k[order],axis=1))/25
    full=(time_left*calls_left*y[order]).sum(axis=1).mean()
    out[a]=[round(float(x),5) for x in levels+[full]]
print(json.dumps(out))
