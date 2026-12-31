import pytest
from dav.renew_null import interval, sample, REPS


def test_deterministic():
    assert sample((1., 8, 22, 384)) == (0, 0)
    assert sample((0., 8, 22, 384)) == (8, 8)
    assert sample((.31, 10, 22, 384)) == sample((.31, 10, 22, 384))
    assert REPS % 16 == 0


def test_intervals():
    assert interval(2, 32) == pytest.approx([1.73102, 20.14747])
    assert interval(0, 32) == pytest.approx([0, 10.71827])
