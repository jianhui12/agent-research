from dav.recur_live import Grant, bind, signed, stream, initial, interact, Pattern, transact
from dav.recur_cases import cases
from random import Random


def test_version():
    g=Grant("a")
    g.sign(0)
    g.revoke()
    assert not g.spend("a",0)
    g.sign(0)
    assert not g.spend("b",0)
    g.sign(1)
    assert g.spend("a",1)
    assert not g.spend("a",1)
    g.sign(3,False)
    assert not g.spend("a",3)


def test_bad_response():
    c=next(cases("dev"))
    row=interact(c,lambda t,n:-1)
    assert len(row)==7 and transact(None,c,row,0)==-1
    assert bind(-1,0)==bind(2,-1)==-1


def test_binding():
    for c in cases("test"):
        assert bind(c.mid,signed(c))==c.final
        assert transact(None,c,[0,2,1],3,expired=True)==-1
        o=initial(c)
        assert len(o["products"])==2 and list(o["users"])==[c.uid]


def test_prompts():
    for c in cases("dev"):
        prompts=[]
        def call(p,n):
            prompts.append(p)
            return n-1
        q,a,m,u,v,y,z=interact(c,call)
        assert len(prompts)==7 and c.reply(q) in prompts[1]
        assert c.utter()[2] not in prompts[2] and c.utter()[2] in prompts[3]
        assert c.both(a) in prompts[2] and c.both(m) in prompts[3]
        assert [a,m,u,v,y,z]==[c.order[3]]*3+[c.edits[3],1,1]


def test_scheduling():
    r=Random(299)
    for _ in range(200):
        a=Pattern()
        n=0
        for i in range(48):
            ask=a.ask()
            a.update(bool(r.getrandbits(1)) if ask else None)
            n+=ask
        assert n==24
