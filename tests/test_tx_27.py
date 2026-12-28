from dav.tx_policy import group_gain,constraints


def test_group_boundary():
    assert group_gain(2,0,15,12)<0<group_gain(2,4,15,12)
    assert group_gain(2,4,5,12)<0
    assert group_gain(2,4,15,4)<0
    assert group_gain(4,4,9,9)<0


def test_spec():
    assert not constraints([("customer","Change my phone and helmet")])
    assert constraints([("customer","Red, size L with 8GB")])>=3
