from itertools import product
from math import prod
from pathlib import Path
import json
import pytest
from dav.renew_watch import Watch, ARMS, SCENES, repaired
from dav.renew_run import run_one


@pytest.mark.parametrize("size", [2, 6])
def test_mixture(size):
    for path in product((0, 1), repeat=size):
        t = Watch(size)
        for j, hit in enumerate(path):
            t.probe(j, hit)
            total = sum((.5 if i == 0 else .5/(size-1)) *
                        prod((.018/.30 if x else .982/.70) for x in path[i:j+1])
                        for i in range(size))
            assert t.evidence == pytest.approx(total)


@pytest.mark.parametrize("p", [.30, .3125, .8, 1.])
def test_ever_under_null(p):
    # 枚举短期内首次放行的概率。
    total = 0.
    for path in product((0, 1), repeat=12):
        detector = Watch(12)
        for j, hit in enumerate(path):
            detector.probe(j, hit)
            if not detector.locked:
                total += p**sum(path)*(1-p)**(12-sum(path))
                break
    assert 0 <= total <= .05
    if p == .30:
        assert total > 0


def test_run_length_and_mixture_differ():
    a, b = Watch(384), Watch(384, True)
    for j in range(12):
        a.probe(j*32, False)
        b.probe(j*32, False)
    assert not a.locked and b.locked
    b.probe(400, False)
    b.probe(432, False)
    assert not b.locked


@pytest.mark.parametrize("scene", SCENES)
def test_guarded_prefix(scene):
    rows = [run_one((scene, 330, 24576, 384, a)) for a in ARMS]
    assert len({r["signature"] for r in rows}) == 1
    for r in rows:
        assert r.get("early_bad", 0) <= r.get("early_writes", 0)
        assert r.get("late_ok", 0) <= r.get("postopp", 0)
        if scene == "fixed_now":
            assert not r.get("premature")
        if scene == "no_fix":
            assert not r.get("late_ok")
    if scene == "hidden_fix":
        assert 5120 <= repaired(scene, 330, 24576) <= 12288


def test_stored_inference():
    from dav.renew_watch import summarize
    from dav.renew_verify import select
    path = Path(__file__).resolve().parents[1]/"docs"/"renew"/"watch90.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf8"))
        assert len(list(select(d, True))) == 384
        assert summarize(d) == dict(matched=d["matched"], ci=d["ci"])
    with pytest.raises(ValueError):
        Watch(1)
    with pytest.raises(ValueError):
        Watch(2).probe(0, 2)
