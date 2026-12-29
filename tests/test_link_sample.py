import pytest
from dav.link_sample import allocate


def sample():
    def row(kind,i,split="train"):
        return dict(group=str(i),id=f"{split}/{i}",kind=kind,several=i%4==0)
    by = dict(train=[row(op,i*8+j) for i,op in enumerate(("modify","return","exchange","cancel"))
                     for j in range(8)],
              dev=[row("modify",i,"dev") for i in [0,7,9,11]])
    return by


def test_separated_and_seeded():
    p = allocate(sample(),{"7"},{"0","7","9","11"},{"9"})
    assert len(p["train"])==12 and len(p["smoke"])==1
    assert {t["group"] for t in p["dev"]}=={"0","11"}
    assert len({t["group"] for rows in p.values() for t in rows}-{"7","9"})==15
    assert "kind" not in p["train"][0] and "several" not in p["dev"][0]
    assert p==allocate({k:v[::-1] for k,v in sample().items()},{"7"},{"0","7","9","11"},{"9"})


def test_fail_on_inadequate_pool():
    with pytest.raises(ValueError):
        allocate(sample(),set(map(str,range(8))),set(),set())
