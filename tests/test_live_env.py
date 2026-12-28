from dav.live_pool import PAIR,request,Q
from dav.live_env import SEED


def test_roles_and_context():
    assert len(set(sum(PAIR.values(),())))==4
    q=request(Q,[{"role":"user","content":"hello"}],SEED,13,"json")
    assert q["options"]["num_predict"]==13
    assert not q["think"] and q["options"]["seed"]==11027
