from dav.op_policy import *


def test_version_16():
    p=build('v16',[],"",None)
    assert type(p).__name__=='V16'
    a,b=routes(.3,15,10)
    assert b>a>0
    a,b=routes(.3,3,4)
    assert a>b
    assert routes(.9,10,4)[0]>routes(.9,10,4)[1]
    assert routes(.8,10,2)[0]==0
    assert routes(.5,10,5)[0]<routes(.5,10,5,exit_model=False)[0]
    assert confidence([],action("cancel_pending_order"))==0
