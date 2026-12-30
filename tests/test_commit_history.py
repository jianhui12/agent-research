"""历史审计只读测试。微型轨迹不依赖模型、参考库或封存数据。"""
from hashlib import sha256
import json

import pytest
from dav import commit_history as ch


def offer(token="A", yes=True, renewed=False):
    return dict(t=dict(action=dict(kwargs=dict(item_ids=["a", "b"]))), token=token,
                approved=yes, renewed=renewed)


def test_only_before_disclosure():
    h = [("customer", "Both, please."), ("agent", {}), ("customer", "Actually, another.")]
    a = ch.describe(h, {1: offer()}, [(3, "A", "accepted")],
                    [dict(kind="dispatch", index=3, issued=1)], 0)
    b = ch.describe(h[:1]+[("agent", {}), ("customer", "No")], {1: offer(yes=False)}, [], [], 0)
    assert a.cell == b.cell == "010"
    assert a.harm == 1 and b.harm == 0
    assert ch.features(h, {"kwargs": {"item_ids": ["c"]}}) == "111"
    assert ch.features([("agent", "Actually only")], {"kwargs": {}}) == "000"


@pytest.mark.parametrize("token,tag", [("A", "retry"), ("B", "renew")])
@pytest.mark.parametrize("strict", [0, 1])
def test_later_writes_never_become_first_harm(token, tag, strict):
    issued = {1: offer(yes=False), 3: offer(token, renewed=True)}
    trace = [dict(kind="invalidated", index=3), dict(kind="dispatch", index=5, issued=3)]
    r = ch.describe([("customer", "Hi")], issued, [(5, token, "accepted")], trace, strict)
    assert r.harm == 0 and not r.immediate
    c = ch.counts([r])
    assert c[tag] == c[tag+"_approved"] == c[tag+"_accepted"] == c["later_accepted"] == 1
    assert c[tag+"_strict"] == strict and c["later_wrong"] == 1-strict
    assert c["renew"] + c["retry"] == 1


@pytest.mark.parametrize("yes,issued,token", [(False, 1, "A"), (True, 0, "A"), (True, 1, "B")])
def test_reject_unauthorized_stale_or_changed_write(yes, issued, token):
    with pytest.raises(ValueError):
        ch.describe([("customer", "Hi")], {1: offer(yes=yes)}, [(3, token, "accepted")],
                    [dict(kind="dispatch", index=3, issued=issued)], 0)


def test_counts_denominators_and_threshold():
    r = ch.Case("100", True, 0, 1)
    correct = ch.Case("100", True, 1, 0)
    late = ch.Case("100", False, 1, 0)
    missing = ch.describe([], {}, [], [], 0)
    model = {"global": (1, 4, 8)}
    x = ch.assess(model, [r, correct, late, missing])
    assert x["counts"]["n"] == 4 and x["harm"]["stratified"]["n"] == 3
    assert x["conditional"]["stratified"]["n"] == 2 and x["unseen"] == 3
    assert x["gate"] == dict(flagged=3, blocked=2, blocked_wrong=1, blocked_strict=1,
                             retained_strict=1, retained_wrong=0, utility_delta=3)
    assert not ch.predict({"global": (1, 5, 0)}, "100")["flag"]


def test_coherent_smoothing_absent_cells_and_no_refitting():
    model = ch.fit([ch.Case("100", True, 0, 1), ch.Case("000", False, 1, 0)])
    assert model["global"] == (2, 1, 2)
    assert model["100"] == (21, 8, 16)
    for cell in ("100", "000", "010"):
        p = ch.predict(model, cell)
        assert p["harm"] == pytest.approx(p["immediate"] * p["conditional"])
    assert ch.predict(model, "010") == ch.predict(model, "global")
    a = ch.assess(model, [ch.Case("000", True, 1, 0)])
    b = ch.assess(model, [ch.Case("000", True, 0, 1)])
    assert a["harm"]["stratified"]["predicted"] == b["harm"]["stratified"]["predicted"]
    assert a["gate"]["flagged"] == b["gate"]["flagged"]


def test_ties_and_missing_classes():
    assert ch.metrics([])["brier"] is None
    assert ch.metrics([(.1, 0)])["auc"] is None
    x = ch.metrics([(.2, 0), (.5, 1), (.5, 0)])
    assert x["auc"] == .75 and x["brier"] == pytest.approx(.18)


def test_customer_isolation_and_digest(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "results" / "dav_live_lattice47"
    path.mkdir(parents=True)
    closed = path.parent / "dav_live_lattice47_pool"
    closed.mkdir()
    (closed / "closed.json").write_text("{}")
    docs = tmp_path / "docs" / "lattice"
    docs.mkdir(parents=True)
    raw = json.dumps(dict(index=0, group="g", arms={"v47": dict(
        hist=[], trace=[], writes=0, y=0)})).encode()
    (path / "panel.jsonl").write_bytes(raw)
    ledger = dict(study="lattice47", sha256=sha256(raw).hexdigest())
    (docs / "lattice47.json").write_text(json.dumps(dict(ledger=ledger)))
    monkeypatch.setattr(ch, "check_arm", lambda *args: None)
    seen = set()
    ch.read_panel("lattice47", seen)
    with pytest.raises(ValueError):
        ch.read_panel("lattice47", seen)
    (path / "panel.jsonl").write_bytes(raw + b"\n")
    with pytest.raises(ValueError):
        ch.read_panel("lattice47", set())
