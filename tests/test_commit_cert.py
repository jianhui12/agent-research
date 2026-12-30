from collections import Counter
from math import comb

import pytest

from dav.commit_bench import ARMS, TEST, contrast, score, sign_p
from dav.commit_cert import (CAL, LIMIT, bound, certify, decisions, develop,
                             select, signature)
from dav.commit_fit import DEV, episode, samples
from dav.commit_plan import words


def test_same_counts_share_uncorrected_executions_but_not_success():
    examples = 0
    changed = 0
    for args in samples(137, 160):
        g, _ = episode(args, {})
        if not g or g[1] < 6:
            continue
        lookup = {}
        for w in words(g[1]):
            key = signature(w)
            if key:
                _, row = episode(args, {g: w})
                x = (row["direct"], row["wrong"])
                if key in lookup:
                    examples += 1
                    assert lookup[key][0] == x
                    changed += lookup[key][1] != row["success"]
                lookup[key] = x, row["success"]
    assert examples > 100 and changed > 0
    assert signature("QA") != signature("PA")
    assert signature("AP") is None


def test_separate_renewal_and_approval_control():
    assert len({CAL, DEV, *TEST.values()}) == 6
    dev, extra = develop(137, 64)
    cert = certify(138, 128)
    plans = select(dev, extra, cert)
    assert set(plans) == set(ARMS)
    assert plans["freeze"].table == plans["v52"].table
    assert plans["freeze"].fused == plans["v52"].fused
    assert not plans["freeze"].renew
    assert not plans["no_fusion"].fused
    assert sum(len(x) for x in cert.values()) < sum(
        bool(signature(w)) for rs in dev.values() for w in rs) + len(extra)
    for group, rs in extra.items():
        assert len({r["n"] for r in rs.values()}) == 1
        for field in ("direct", "success", "wrong", "early"):
            assert rs["A"][field] == dev[group]["A"][field]
    for g in dev:
        for label in ("v52", "fixed_cert", "no_fusion", "no_pause", "odds2"):
            assert bound(cert, g, plans[label].word(g)) <= LIMIT
        assert "AP" not in plans["no_pause"].word(g)
    assert len(decisions(dev, extra, cert, plans)) == 36
    out = score("shift", 139, 40, plans, dev, extra)
    overall = out["overall"]
    for row in overall.values():
        assert row["n"] == 120 and row["stale"] == row["blocked"] == 0
        assert row["writes"] == row["success"]+row["wrong"]
    assert overall["freeze"]["success"] + overall["v52"]["recovered"] == overall["v52"]["success"]
    assert overall["v52"]["wrong"] == overall["freeze"]["wrong"]
    assert out["forecasts"]["direct_n"] == overall["v52"]["direct"]


def test_fused_probe_may_rescue_when_ordinary_offer_is_unsafe():
    g = (4, 3, 1)
    rows = {"": Counter(), "A": Counter(success=19, wrong=8, direct=27)}
    alt = dict(rows, Q=Counter(success=7), QA=Counter(success=12, wrong=1, direct=6))
    cert = {g: {signature("A"): (8, 27, .8), signature("QA"): (1, 6, .9)}}
    plans = select({g: rows}, {g: alt}, cert)
    assert plans["v52"].word(g) == "Q"
    assert plans["no_fusion"].word(g) == ""
    assert plans["fixed_cert"].word(g) == ""


def test_paired_statistics():
    for n in range(1, 21):
        for i in range(n+1):
            p = min(1, sum(comb(n, k) for k in range(min(i, n-i)+1))*2/2**n)
            assert sign_p(i, n-i) == pytest.approx(p)
    assert sign_p(0, 0) == 1
    assert contrast([Counter(win=3, loss=2, n=10)])["delta"] == .1
