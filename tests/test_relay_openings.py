import pytest
from dav.relay_run import opening, FIELDS
from dav.relay_openings import score


@pytest.mark.parametrize("reg,now,kind", [
    (0,4,"continuous"), (0,5,"clear"), (8,10,"new"), (10,10,"continuous"),
    (12,15,"clear"), (11,22,"new"), (20,22,"continuous"), (8,29,"clear"),
    (8,30,"new"), (30,30,"continuous"), (32,38,"continuous")])
def test_phase(reg,now,kind):
    assert opening(reg,now,5,30,[(10,15,.1),(20,25,.2)])==kind


@pytest.mark.parametrize("scene",["silent","pulses"])
def test_classify(scene):
    row,counts=score((scene,4618,12288,384,"monitor"))
    assert row[FIELDS.index("opens")] == sum(counts)
    assert row[FIELDS.index("early")] == counts[0]


def test_archived_partitions():
    from dav.relay_verify import read
    from dav.relay_openings import SCENES
    audit=read("openings99")
    assert not audit["changes"]
    trials=read("long99")
    count=episodes=0
    for d in read("shift97"),trials["low"],trials["high"]:
        for label,rows in d["paired"].items():
            if label.split("/")[0] not in SCENES:
                continue
            sub=audit["paired"][str(d["quota"])+"/"+label]
            for r,y in zip(rows,sub,strict=True):
                count+=1
                episodes+=d["n"]
                assert min(y)>=0
                assert sum(y)==r[FIELDS.index("opens")]
                assert y[0]==r[FIELDS.index("early")]
    assert count==audit["streams"]==544
    assert episodes==audit["episodes"]==19660800
