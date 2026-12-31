"""核查事后样本没有混回主比较，以及各场景的计费、交互和危险计数。"""
from dav import tide_limit as limit
from dav.tide_verify import read, jobs


def seeds(d):
    return [z for seq in d["seeds"].values() for z in seq]


def test_separate_keys():
    original = set()
    for name in ("dev103", "pilot104", "trial105", "final108"):
        original.update(seeds(read(name)))
    fresh = seeds(read("fresh109"))
    stress = read("limit109")
    assert len(original) == 420
    assert len(set(fresh)) == len(fresh) == 36
    assert original.isdisjoint(fresh)
    assert set(stress["seeds"]) == set(limit.SCENES)
    assert all(tuple(row) == limit.SEEDS for row in stress["seeds"].values())
    assert len(set(limit.SEEDS)) == 24
    assert not set(limit.SEEDS).intersection(original.union(fresh))


def test_extra_rows():
    for name, count in (("fresh109", 468), ("limit109", 384)):
        d = read(name)
        assert (d["n"], d["quota"]) == (24576, 512)
        assert sum(1 for _ in jobs(d, True)) == count
    a = read("verify109")
    assert a["replayed"] == a["streams"] == 3480 and a["full"]
    assert a["formal_keys"] * 24576 == a["customers"] == 8945664
    assert a["formal"] == 24576 * (144 * 8 + 220 * 7)


def test_selective_miss_counterexample():
    d = read("limit109")
    def counts(scene):
        rows = d["paired"][scene + "/mix"]
        return sum(int(r[d["fields"].index("dangerous")] > 0) for r in rows)
    assert counts("sound") == counts("dark") == 0
    assert counts("biased") == 22 and counts("jump") == 4
