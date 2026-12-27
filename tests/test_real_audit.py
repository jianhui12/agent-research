"""The real pilot auditor is independent of the inference worker."""
from pathlib import Path
import runpy

import numpy as np


audit = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "analyze_real.py"))


def test_invalid_is_separate_from_misses_and_false_alarms():
    data = [
        dict(verify=label, wrong=wrong)
        for label, wrong in (("fail", True), ("pass", True), ("pass", True),
                              ("fail", False), ("pass", False), (None, True))
    ]
    assert audit["confusion"](data, "wrong") == [1, 2, 1, 1, 1]


def test_pairs_use_signed_deltas_and_ties():
    boot = np.array([[0, 1, 2], [0, 1, 2]])
    assert audit["stats"]([1., -1., 0.], boot) == [0., 0., 0., 1, 1, 1]
    assert audit["stats"]([-1., -2., 0.], boot) == [-1., -1., -1., 2, 1, 0]


def test_exclude_different_equations_from_blind_repeat():
    def entry(k, num, value):
        return dict(node=k, prompt=f"Expression: ({num} * 2) + 1.", value=value)
    calls = [entry("D0", 2, 6), entry("D1", 6, 13)]
    calls += [entry("D2", 1, 3)] * 5
    calls += [entry("D0", 2, 5), entry("D1", 5, 11)]
    r = dict(calls=calls, arms={"global": dict(ids=[7, 8])},
             diagnostics=[dict(node="D0", local=5, local_wrong=True, valid_input=True, verify="pass"),
                          dict(node="D1", local=13, local_wrong=False, valid_input=True, verify="pass")])
    res = audit["retry_metrics"]([r])
    assert res["n"] == res["saved"] == 1
    assert res["audit"] == [0, 1, 0, 0, 0]
    assert res["disagreement"] == [1, 0, 0, 0, 0]
