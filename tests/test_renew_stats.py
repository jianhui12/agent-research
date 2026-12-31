from dav.renew_stats import bottom, contrast


def test_paired():
    assert bottom([1, 7, 6, 2, 21, 10, 8, 5]) == 1.5
    d = dict(fields=["success"], n=100, seeds={"x": list(range(4))},
             paired={"x/a": [[1], [30], [52], [44]], "x/b": [[0], [29], [51], [43]]})
    r = contrast(d, ["x"], "a", "b", reps=100)
    assert r == {"mean": [1., 1., 1.], "tail": [1., 1., 1.], "wins": 4, "ties": 0}
