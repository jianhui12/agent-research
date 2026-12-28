from dav.live_agent import Agent,policy,parse,say
from dav.live_run import approval_flag, executable


def test_retraction():
    a=dict(name="return_delivered_order_items",kwargs=dict(item_ids=["x","x"]))
    b=dict(name=a["name"],kwargs=dict(item_ids=["x"]))
    assert policy("v0").select([],a,b,1)==b
    assert policy("count").select([],a,b,1)==a
    assert policy("v0").select([],a,b,2)["name"]=="respond"
    assert not approval_flag([("customer","Yes but not the second one.")])
    assert not parse("{}",{"respond"})
    assert executable(dict(name="calculate",kwargs={"expression":"2**100"}))["name"]=="respond"


def test_pool_launch(monkeypatch):
    from dav import live_pool
    from types import SimpleNamespace
    monkeypatch.setattr(live_pool,"gpu_stats",lambda _: "17000,0")
    monkeypatch.setattr(live_pool.sp,"check_output",lambda *a,**kw:"f"*64)
    assert live_pool.launch(SimpleNamespace(volume="ollama",image="image"),1,"id")=="f"*64


def test_visible_prefix():
    from dav.live_agent import bind_order
    draft={"name":"get_order_details","kwargs":{"order_id":"W123"}}
    assert bind_order(draft,[("customer","#W1234")])==draft
    assert bind_order(draft,[("customer","#W123")])["kwargs"]["order_id"]=="#W123"
    assert bind_order(draft,[("agent","#W123")])==draft
