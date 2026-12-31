from dav.recur_cross import read
from dav.recur_confirm import confirm
from dav.recur_cases import N
from dav.recur_replay import ARMS,STRESS
import pytest


def test_artifacts():
    raw=read("test126")
    assert raw["split"]=="test" and raw["manifest"]==read("manifest124")["test"]
    assert raw["manifest"][0]==384
    assert sum(x["calls"] for x in read("dev125")["results"].values())==112
    assert set(raw["results"])=={"qwen3:8b","gemma2:9b"}
    assert all(v>0 for v in raw["vram"].values())


@pytest.mark.parametrize("model",["qwen3:8b","gemma2:9b"])
def test_entry(model):
    raw=read("test126")
    audit=read("audit138")["results"][model]
    extra=read("replay138")["models"][model]
    rows=raw["results"][model]["rows"]
    assert len(rows)==384
    assert audit["stats"]==raw["stats"][model]
    assert audit["stage"]["calls"]==raw["results"][model]["calls"]
    assert confirm(rows)["arms"]==audit["stats"]["arms"]
    assert set(extra["counts"])==set(ARMS+STRESS)
    for a,x in extra["counts"].items():
        assert sum(x[:3])==384 and x[0]==sum(extra["per"][a])
        assert 0<=x[7]<=x[6]<=192
        assert x[8]>=x[9]
        if a in ARMS[:10]:
            assert x[3]<=192
    for new,ref in (("regret","adaptive"),("even","alternate")):
        assert extra["counts"][new][:3]==audit[ref]["out"]
    assert extra["counts"]["expired"][:3]==[0,0,384]
    assert sum(x[0] for x in extra["styles"])==8*N
    assert sum(x[3] for x in extra["styles"])==8*16
    assert extra["counts"]["blind"][:4]==extra["counts"]["blind_dead"][:4]
