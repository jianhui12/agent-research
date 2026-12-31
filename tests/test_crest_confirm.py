from dav.crest_confirm import contrast
from dav.crest_live import keys


def test_exact():
    assert contrast([1]*8,[0]*8)==[8,0,1/128,100.,100.,100.]
    assert contrast([0,-1],[0,0])==[0,0,1.,0.,0.,0.]
    assert keys("test")==list(range(10,178))
