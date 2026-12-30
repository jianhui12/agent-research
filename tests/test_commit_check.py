from dav.commit_cert import Rule
from dav.commit_check import Separate, restore, run_one
from dav.commit_fit import cells, episode, name, samples
from dav.commit_world import World


def test_read_only_audit_preserves_frozen_decisions():
    ds = {name(g): dict(plans={"v52": "QA" if g[1] == 3 else "PA"}) for g in cells()}
    rule = restore(ds, "v52")
    assert len(rule.fused) == 9
    for args in samples(137, 80):
        _, m = episode(args, rule.table, True, rule.fused)
        r = run_one(World, args, rule)
        assert all(r[k] == m[k] for k in set(r) & set(m))
        assert r["recovered"] == r["after_yes"] + r["on_offer"] + r["before_offer"]


def test_intervention_changes_only_followup_random_keys():
    r = Rule({g: "A" for g in cells()}, set(), True)
    for args in samples(137, 24):
        assert World(*args).view() == Separate(*args).view()
        assert run_one(World, args, r) == run_one(Separate, args, r)
    a = World(0, 137, "standard", 6)
    b = Separate(0, 137, "standard", 6)
    a.step("probe")
    b.step("probe")
    assert a._draw("answer", 1) != b._draw("answer", 1)
    assert a._draw("quit_question", 1) != b._draw("quit_question", 1)
    assert a._draw("disclose_probe", 1) == b._draw("disclose_probe", 1)
