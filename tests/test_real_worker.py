from dav.ollama_worker import decode


def test_parse_requires_typed_json():
    assert decode('{"result":-17}',False)==-17
    assert decode('{"verdict":"FAIL"}',True)=="fail"
    assert decode('{"verdict":"PASS"}',True)=="pass"
    for bad in ('oops','{"result":true}','{"result":"7"}','[]'):
        assert decode(bad,False) is None
    assert decode('{"verdict":"maybe"}',True) is None
