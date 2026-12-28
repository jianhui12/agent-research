from dav.live_agent import policy,say


def test_version_9():
    p=policy('v9')
    assert type(p).__name__=='V9'
    a=dict(name="cancel_pending_order",kwargs=dict(order_id="#W1",reason="ordered by mistake"))
    h=[('customer','Ordered by mistake.')]
    suggested=p.select(h,a,say("I will proceed."),1)
    q=p.constrain(h,suggested)
    assert q['name']=='respond' and '#W1' in q['kwargs']['content']
    approved=h+[('agent',q),('customer','Yes, please.')]
    assert p.redeem(approved)==a
    assert p.redeem(approved) is None
    for text in ('ordered by mistake','yes, but not this one','no','yes, use another card','yes unless charged'):
        r=p.constrain(h,a)
        assert p.redeem(h+[('agent',r),('customer',text)]) is None
    p.constrain(h,a)
    assert p.redeem(h+[('agent',say('something else')),('customer','Yes')]) is None
    p.constrain(h,a)
    assert p.redeem(approved+[('agent',q),('customer','Yes')]) is None
    b=dict(name='exchange_delivered_order_items',kwargs=dict(order_id='#W2',item_ids=['a'],new_item_ids=['b'],payment_method_id='card'))
    r=p.constrain(h,b)
    b["kwargs"]["payment_method_id"]="another"
    assert p.redeem(h+[('agent',r),('customer','I confirm')])['kwargs']['payment_method_id']=='card'
