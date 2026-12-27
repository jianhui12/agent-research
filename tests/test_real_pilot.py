from dav.real_pilot import ARMS,Calls,task,fill,check,recover,episode,answers,diagnostics


class Fixed:
    def infer(self,text,verify,seed):
        return dict(value="fail" if verify else 6,seconds=0.,input=1,output=1,
                    invalid=0,model_s=0.,raw="fixture")


def test_callbacks_use_pending_parents_charge_and_keep_evidence():
    s,c,meta=task(900,0)
    book=Calls(Fixed(),meta["case"])
    fill(s,meta,book)
    s.graph.versions["D0@v1"].value=99
    s.record_verification("D0@v1","fail")
    result=recover(s,"D0@v1",meta,book)
    assert result.transaction_status=="committed" and result.recovery_spent==7
    assert len(result.replacements)==7
    assert s.observations=={"D0@v1":"fail"} and s.current_version_id("D0")=="D0@v2"
    rows=[t for t in book.cache.values() if t["node"]=="D1" and t["role"]=="retry"]
    assert len(rows)==1 and "(6 *" in rows[0]["prompt"]
    assert not any("99 *" in t["prompt"] for t in rows)


def test_pairing_distinguishes_inputs_versions_and_roles():
    b=Calls(Fixed(),7)
    for expr in ("a","a","b"):
        b.ask("initial","D0",1,expr)
    b.ask("retry","D0",2,"a")
    b.ask("verify","D0",1,"a",7)
    assert b.log==[0,0,1,2,3]
    assert b.metrics(b.log)["output"]==5


def test_propagated_wrong_answer_is_locally_valid():
    s,c,meta=task(901,0)
    meta["specs"]["D0"]=(2,1,3)
    meta["specs"]["D1"]=(None,2,0)
    b=Calls(Fixed(),meta["case"])
    fill(s,meta,b)
    s.graph.versions["D1@v1"].value=12
    row=diagnostics(s,meta,b,answers(s,meta))[1]
    assert row["exposed"] and row["wrong"] and not row["local_wrong"]


def test_frozen_budgets_and_all_policies():
    for ep in (0,1):
        r=episode(999,ep,Fixed())
        assert list(r["arms"])==list(ARMS)
        a=r["arms"]
        assert a["none"]["verify"]==a["none"]["recover"]==0
        assert a["global"]["recover"]==7
        assert a["local"]["verify"]==a["local"]["recover"]==3
        for u,x in a.items():
            assert x["failed"] and x["ve"]<=224
            assert len(x["ids"])==x["verify"]+x["recover"]
