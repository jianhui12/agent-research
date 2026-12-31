from dav.renew_trial import SCENES, ARMS, START, REPS
from dav.renew_run import run_one


def test_keys():
    keys = [START+100*j+i for j in range(len(SCENES)) for i in range(REPS)]
    assert len(set(keys)) == 112 and min(keys) > 384504
    assert "legacy" in ARMS and "risk" in ARMS


def test_profiles():
    for name in SCENES:
        r = run_one((name, 477, 640, 10, "risk"))
        assert r["used"] <= 10
        assert r["success"] == sum(r.get(f"ok{i}", 0) for i in range(3))
        assert r["wrong"] == sum(r.get(f"err{i}", 0) for i in range(3))
