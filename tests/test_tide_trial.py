from dav.tide_run import FIELDS,run_one
from dav.tide_trial import ARMS,SCENES


def test_trial_arms():
    for a in ARMS:
        x=dict(zip(FIELDS,run_one(("archive",54823,8192,320,a,"relay"))))
        if a=="solo": assert not x["pairs"]
        if a=="pause": assert x["pairs"]>0
        assert x["starts"]>=2 and x["known_n"]>=48
    assert len(SCENES)*len(ARMS)*24==1152
