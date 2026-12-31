from dav.stream_hold import ARMS, STRESS, Limits, REPS, interval, evaluate


def test_cost_and_error_cutoffs_never_filter_individual_customers():
    cap = Limits(50)
    for i, (w, steps) in enumerate([(0, 6), (1, 6), (0, 6), (1, 5), (0, 8)]):
        cap(i, dict(success=1-w, wrong=w, steps=steps))
    assert (cap.joint_cap, cap.step_cap, cap.wrong_cap) == (2, 3, 2)
    for i in range(50):
        cap(i+5, dict(success=1, wrong=0, steps=10))
    assert cap.step_cap == 32 and cap.wrong_cap == 2


def test_metrics_and_monitor_timing():
    for k, rule in ARMS.items():
        t = evaluate(rule, "decouple", 553, 111)
        assert t["joint_cap"] <= min(t["wrong_cap"], t["step_cap"]) <= t["success"]
        assert all(a <= b for a, b in zip(t["counter"], t["pairs"]))
        assert t["recovered"] <= t["writes"] <= t["size"]
        if k == "both":
            for c, y, applied in zip(t["alarm"], t["new"], t["activated"]):
                start = min(c or 111, y or 111)
                assert applied == (start if start < 111 else None)
    assert set(STRESS) == {"both", "exit", "free"}


def test_constant_paired_difference_has_zero_se():
    assert interval([1.25]*REPS) == [1.25]*3
