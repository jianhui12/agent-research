from dav.pair_v0959 import run


def test_fixed_limit_is_not_an_exact_leaf():
    class F:
        nodes=0
        jobs={2:1.,1:2.}
        def step(self,k):
            self.jobs.pop(k)
            self.nodes+=1
    f=F()
    run(f,1)
    assert f.nodes==1 and list(f.jobs)==[1]
