from dav.live_agent import policy,say


def test_version_8():
    p=policy('v8')
    assert type(p).__name__=='V8'
    import json
    it=dict(name='Bag',item_id='old',product_id='P')
    values={k:dict(available=True,options=dict(color='red',size=k)) for k in ['small','large']}
    h=[('customer','Please exchange the Bag for red.'),
       ('agent',dict(name='get_order_details',kwargs=dict(order_id='O'))),
       ('tool',json.dumps(dict(items=[it]))),
       ('agent',dict(name='get_product_details',kwargs=dict(product_id='P'))),
       ('tool',json.dumps(dict(variants=values)))]
    a=dict(name='exchange_delivered_order_items',kwargs=dict(order_id='O',item_ids=['old'],new_item_ids=['bad'],payment_method_id='pay'))
    assert 'which size' in p.constrain(h,a)['kwargs']['content']
    q=p.constrain(h+[('customer','large')],a)
    assert q['name']=='respond' and 'large' in q['kwargs']['content'] and 'pay' in q['kwargs']['content']
    assert a['kwargs']['new_item_ids']==['bad']
    for text in ('not large','small or large','small large'):
        assert p.constrain(h+[('customer',text)],a)==a
    a['kwargs']['item_ids']*=2
    assert p.constrain(h,a)==a
