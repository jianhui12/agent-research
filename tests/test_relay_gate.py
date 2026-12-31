import pytest
from dav.relay_gate import minimum, successors, Unlock


@pytest.mark.parametrize("q", [.03,.075,.13,.22])
def test_reachable(q):
    for k in (1, 5, 20, 80, 400):
        a = (1-q)**k
        assert minimum(a,q) == k
        assert minimum(a*.999,q) == k+1
        for factor in (.4,1.001,1.2,4,20):
            e = min(.998,a*factor)
            g,b = successors(e,q,.006,k)
            assert 0 <= b <= e+1e-10 and e <= g+1e-10 and g <= 1
            assert q*b+(1-q)*g == pytest.approx(e)
            assert .6*b+.4*g <= e+1e-12
            if e>=a:
                assert g >= a/(1-q)-1e-12
            if e>=a/(1-q):
                assert b >= a/(1-q)-1e-12


@pytest.mark.parametrize("a", ["flat","fast","pace","fixed","plain","dense","joint"])
def test_uniform_boundary(a):
    # 精确枚举高错误率边界下所有短序列，达到阈值即停。
    def search(path):
        u = Unlock(a, 1, 10, alpha=.18, threshold=.6, sensitivity=.9)
        for i,y in enumerate(path):
            u.observe(i, y, 10-i)
            if u.open:
                return 1.
            if u.e == 0:
                return 0.
        if len(path)==10:
            return 0.
        return .54*search(path+[1])+.46*search(path+[0])
    assert search([]) <= .090000001


def test_no_borrow():
    u = Unlock("joint", 4, 384)
    assert u.alpha == pytest.approx(.001)
    assert not u.time(0, 384, 180)
    assert u.time(0, 384, 8000)
    for j in range(120):
        if u.open:
            break
        u.observe(8*j, 0, 384-j)
    assert u.open
    with pytest.raises(ValueError):
        u.observe(999, 0, 1)
