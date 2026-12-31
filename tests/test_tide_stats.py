import pytest
from dav.tide_stats import compare,contrasts
from dav.tide_run import FIELDS


def test_identical():
    d=dict(n=100,seeds={"s":[3,5,7,9]},paired={})
    for a in ("a","b"):
        d["paired"]["s/"+a]=[[i if f=="success" else 0 for f in FIELDS] for i in range(4)]
    v=compare(d,"a","b",["s"],100)
    assert v["tie"]==4 and v["pp"]==v["tail"]==[0.]*3
    for r in d["paired"]["s/a"]:
        r[0]+=2
        r[FIELDS.index("dangerous")]=2
        r[FIELDS.index("used")]=8
    x=compare(d,"a","b",["s"],100)
    assert x["win"]==4 and x["pp"]==x["tail"]==x["cost"]==[2.]*3
    assert x["danger_pp"]==[100.]*3
    d["paired"]["s/b"].pop()
    with pytest.raises(ValueError): compare(d,"a","b",["s"],100)
