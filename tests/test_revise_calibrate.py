from math import comb

from dav.revise_calibrate import ALL, ALPHA, FAMILY, ci, infer
from dav.revise_model import kernel, prior


def test_public_signature_matches_every_prior():
    for models, quit_p, p in FAMILY:
        for m in models:
            assert abs(sum(sum(prior(m, b)[2:]) for b in (0, 1))/2-p) < 1e-12
            for theta in (0., .35, .7, 1.):
                reply = kernel((m, theta), "V", 1, 1)
                assert reply["quit"] == quit_p
                assert abs(reply["change"]/(1-quit_p)-(.93-.47*theta)) < 1e-12
                n = 10000
                q = round(n*quit_p)
                c = round((n-q)*p*(.93-.47*theta))
                keys, _ = infer(dict(n=n, quit=q, change=c))
                assert any(a == m and z >= theta for a, z in keys)


def test_no_information_and_incompatible_batch_fall_back_to_full_set():
    assert ci(0, 0) == (0., 1.)
    assert infer(dict(n=0, quit=0, change=0))[0] == ALL
    keys, meta = infer(dict(n=2000, quit=2000, change=0))
    assert keys == ALL and meta["fallback"]
    assert infer(dict(n=1000, quit=45, change=330)) == infer(
        dict(n=1000, quit=45, change=330, hidden=1000, model="base"))


def test_two_tail_binomial_coverage():
    for n in (1, 5, 16, 40):
        bins = [ci(i, n) for i in range(n+1)]
        for j in range(1, 100):
            p = j/100
            error = sum(comb(n, i)*p**i*(1-p)**(n-i) for i, (lo, hi) in enumerate(bins)
                        if p < lo or p > hi)
            assert error <= 2*ALPHA+1e-12
