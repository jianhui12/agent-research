"""合成开发轨迹检验，不读真实客户或推理池。"""
import json
from random import Random

import pytest

from dav.suffix_report import PANEL_SEED, check_calls, exact, report, verify
from dav.tau_tasks import PIN, seed
from dav.tx_trial import SEED, digest, summarize
from dav.suffix_report import mechanism
from dav.suffix_policy import Need, score


ARMS = ["plain", "clone_v30", "fresh_1_v30", "fresh_2_v30", "v30"]


def fake(i, fork):
    task = dict(id="private-task-" + str(i), group="private-group-" + str(i), index=i)
    order = ARMS.copy()
    Random(seed(SEED, task["id"], "order")).shuffle(order)
    arms = {}
    paths = set()
    for a in order:
        replica = fork and a.startswith("fresh_")
        changed = replica and a == "fresh_2_v30"
        wins = a != "plain" and not changed and fork
        state = ["state", "memory", 9., 10, 2]
        prefix = "branch" if a != "plain" else "plain"
        nodes = []
        if replica:
            nodes.append(["independent", prefix, digest(a), state])
            prefix = a
        nodes.append(["user", prefix, digest("req"), state])
        calls = [dict(role="user", request="req", model="customer", answer="reply",
                      cached=False, shared=prefix in paths, seconds=.5,
                      seed=seed(SEED, task["id"], "user", 0))]
        paths.add(prefix)
        hist = [["customer", "private-text"]]
        if changed:
            hist += [["agent", dict(name="cancel_pending_order", kwargs={"order_id": "private-id"})]]
        arms[a] = dict(y=int(wins), s=6., reason="stop", nodes=nodes, path=prefix,
                       hist=hist, steps=len(hist)-1, review=0, writes=int(changed),
                       flagged=0, invalid=0, errors=0, event=None, calls=calls)
    return task, dict(task, order=order, arms=arms)


def test_user_denominator_and_empty_fork():
    rows = [fake(i, bool(i))[1] for i in range(2)]
    aa = verify(rows[:1], ARMS)["aa"]
    assert aa["matched"] == 0 and aa["write_rate"] is None and aa["y_rate"] is None
    v = verify(rows, ARMS)
    assert v["clone_equal"] == 2 and v["cached"] == 0
    assert v["aa"] == dict(any_fork=1, matched=1, all_called=1, fresh_calls=2,
                           changed_y=1, changed_write=1, y_rate=1., write_rate=1.)
    rows[1]["arms"]["fresh_1_v30"]["nodes"][0][3][1] = "different"
    assert verify(rows, ARMS)["aa"]["matched"] == 0


def test_same_next_and_later_write():
    needs = [("a", .46, 0), ("b", .56, 0)]
    s = score([Need(*x) for x in needs], 12, 9)
    ev = dict(kind="suffix", t=12, b=9, late=False, needs=needs, review=False,
              gains={"full": s.gain}, slack=5.5, spare_steps=3)
    common = [["agent", {"name": "respond", "kwargs": {"content": "check"}}]]
    state = ["db", "ticket", 12, 9, 2]
    a = dict(trace=[ev], nodes=[["action", "prefix", "a", state]], hist=common, y=0)
    b = dict(nodes=[["propose", "prefix", "b", state]], y=0,
             hist=common + [["agent", {"name": "cancel_pending_order", "kwargs": {}}]])
    out = mechanism([dict(arms={"v30": a, "local30": b})])
    assert out["users"]["flip_local"] == out["users"]["flip_noExit"] == 1
    assert out["vs_local"]["same_next_changed_write"] == 1
    assert out["vs_local"]["same_next_changed_y"] == 0


def test_cache_collision_clone_and_timeout():
    fresh = "fresh_1_v30"
    e = fake(1, True)[1]["arms"][fresh]
    c = e["calls"][0]
    c["cached"] = True
    with pytest.raises(ValueError):
        check_calls(e, fresh, {})
    c["cached"] = False
    seen = {}
    check_calls(e, fresh, seen)
    c["shared"] = True
    with pytest.raises(ValueError, match="独立续跑"):
        check_calls(e, fresh, seen)
    e["calls"] = []
    e["reason"] = "timeout"
    assert check_calls(e, fresh, {}) == (0, 0)
    row = fake(0, True)[1]
    row["arms"]["clone_v30"]["s"] += 1
    with pytest.raises(ValueError, match="共享重放"):
        verify([row], ARMS)


def test_paired_and_redacted(tmp_path):
    assert exact(0, 0) == 1 and exact(6, 0) == exact(0, 6) == .03125
    p = tmp_path/"dav_live_sf30b"
    p.mkdir()
    dev, rows = map(list, zip(fake(0, False), fake(1, True)))
    manifest = dict(phase="dev", cache="None", tasks=dev, total=2, done=2, k=2,
                    deadline=20., steps=18, arms=ARMS, pid=1, commit="abc",
                    panel_seed=PANEL_SEED, seed=SEED, candidate_log=1,
                    source=PIN, models={"customer": "digest"}, wall=2.)
    (p/"manifest.json").write_text(json.dumps(manifest))
    (p/"panel.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (p/"errors.jsonl").write_text("")
    (p/"summary.json").write_text(json.dumps(summarize(rows, ARMS)))
    for ext, text in {".job": "abc PID=1", ".tests.log": "passed",
                      ".smoke.log": "DONE 1", ".log": "DONE 2"}.items():
        p.with_suffix(ext).write_text(text)
    result = report(p, dev)
    assert result["arms"]["v30"]["rescued"] == 1
    vs = result["vs"]["plain"]
    assert vs["wtl"] == [1, 1, 0] and vs["p"] == 1.
    assert vs["delta_pp"] == [50., 0., 100.] and vs["dt_s"] == [0., 0., 0.]
    assert result["vs"]["fresh_2_v30"]["paired_write"] == 1
    assert "private-" not in json.dumps(result)
    manifest["phase"] = "hold"
    (p/"manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        report(p, dev)
