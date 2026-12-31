import pytest
from dav.crest_orders import action,build


def fake():
    prod={str(i):dict(name="商品",variants={str(10*i+j):dict(available=True,options={"color":str(j)}) for j in range(4)}) for i in (1,2)}
    items=[dict(item_id=str(i*10),product_id=str(i)) for i in (1,2)]
    return dict(users={"u":{"payment_methods":{"m":{"source":"card"}}}}, products=prod,
                orders={"r":dict(items=items,status="pending",user_id="u")})


def test_build():
    db=fake()
    t=build(db)[0][0]
    assert t==build(db)[0][0]
    assert len({tuple(action(t,x)[1]["new_item_ids"]) for x in range(4)})==4
    db["orders"]["r"]["status"]="done"
    assert not build(db)


@pytest.mark.parametrize("x",[-1,4,None,True])
def test_invalid(x):
    with pytest.raises(ValueError):
        action(build(fake())[0][0],x)
