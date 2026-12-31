from dav.crest_verify import load


def test_replay_identity():
    v=load("verify121")
    assert sum(v["streams"].values())==v["replayed"]==6704
    assert v["total"]==v["replayed"]*24576
    assert v["policy_main"]==v["formal"]*10
    assert v["with_prices"]==5440*24576
    assert v["tails"]["main/surge"]==[8959,17,0,13]


def test_trace_costs():
    d=load("post121")
    assert len(set(d["seeds"]))==64
    assert min(d["seeds"])>710100+200
    for key,rows in d["paired"].items():
        assert len(rows)==64
        for row in rows:
            r=dict(zip(d["fields"],row,strict=True))
            assert r["used"]+5*max(r["nrecent"],r["nrandom"])<=2048
            assert max(r["recent"],r["random"])<=r["trigger"]


def test_frozen_models():
    live=load("test114")
    audit=load("rescore120")
    for model,row in live["results"].items():
        assert live["vram"][model]>0
        assert row["out"]==audit["test"][model]["out"]
        assert row["calls"]==1008
        assert row["out"]["expired"][:3]==[0,0,168]
    assert sum(x["calls"] for x in load("dev113")["results"].values())==120


def test_source_extension():
    x=load("patch120")
    y=load("span122")
    assert y["worst"][0]==y["formula"]==3
    for model in x:
        base=x[model]["modes"]["source"]
        ext=y["live"][model]
        assert sum(base[:3])==sum(ext[:3])==168
        assert ext[3]==84 and base[3]==168
        assert base[0]-ext[0]<=ext[-1]
