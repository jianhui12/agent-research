from collections import Counter
import pytest

from dav.commit_fit import cells, episode, fit, samples
from dav.commit_plan import Policy, base_plans, best, estimate, words


def view(b, ticket=False, version=0):
    return dict(done=False, written=False, values=(0,)*6, left=b, risk=1,
                ticket=ticket, version=version)


def test_renewal_is_a_new_adjacent_authorization():
    p = Policy(6, {(6, 6, 1): "APA"})
    for v, action, response in [
            (view(6), "offer", "approved"), (view(5, True), "probe", "changed"),
            (view(4, False, 1), "offer", "approved"),
            (view(3, True, 1), "write", "written")]:
        assert p.choose(v) == action
        p.observe(v, action, response)
    assert p.choose(dict(view(2, False, 1), written=True)) == "receipt"


def test_changed_payload_or_version_cannot_inherit_approval():
    for change in [dict(values=(2,)*6), dict(version=1), dict(left=2)]:
        p = Policy(4, {(4, 4, 1): "A"})
        assert p.choose(view(4)) == "offer"
        p.observe(view(4), "offer", "approved")
        assert p.choose(dict(view(3, True), **change)) == "stop"


def test_closed_loop_invariants_all_small_plans():
    # 相同补项前缀后每一个词都经过环境，检查未修订写入由末尾 A 独占。
    for args in samples(137, 36):
        g, _ = episode(args, {})
        if g:
            for w in words(g[1]):
                cell, m = episode(args, {g: w})
                assert cell == g and m["steps"] <= args[-1]
                assert not m["direct"] or w.endswith("A")
                assert not m["wrong"] or m["hidden"]
                if m["recovered"]:
                    assert episode(args, {g: w}, renew=False)[1]["success"] == 0


def test_fitted_arm_and_empty_groups():
    rows, skipped = fit(137, 15)
    assert sum(rs[""]["n"] for rs in rows.values()) + skipped == 45
    assert set(cells()) == set(rows)
    for g, rs in rows.items():
        w = base_plans(g, rs)["v51"]
        assert len({r["n"] for r in rs.values()}) == 1
        assert rs[w]["success"] - 4*rs[w]["wrong"] == max(
            r["success"] - 4*r["wrong"] for r in rs.values())
    assert estimate(Counter()) == 1
    assert best({"A": Counter(), "": Counter()}) == ""
    with pytest.raises(ValueError):
        Policy(4, {(4, 4, 1): "AA"}).choose(view(4))
