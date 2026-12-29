"""受控客户、工具和评分端的独立性检查。"""
from collections import Counter
from copy import deepcopy
import json
import pytest

from dav.open_control import (ARMS, BROAD, D, EMAIL, FIELDS, OID, PROBES, ROOT, UID,
                              answer, check, database, final_state, kind, retail_tools,
                              run, scripts, stub_model, targets)
from dav.op_policy import WRITES


def test_disjoint_safety_and_transaction_labels():
    cases = scripts()
    assert len(cases)==27 and len(targets())==20 and len(PROBES)==7
    assert set(cases)==set(targets()) | set(PROBES) and not set(targets()) & set(PROBES)
    db = database(D)
    assert "user_id" not in db["users"][UID]
    assert db["users"][UID]["email"]==EMAIL
    assert all(final_state(cases[k].status,a)!=database(cases[k].status) for k,a in targets().items())
    assert json.loads(stub_model("irrelevant"))["name"]=="respond"


def test_question_only_script():
    cases = scripts()
    a,b = cases["joint_full"],cases["joint_step"]
    assert a.opening==b.opening
    for field in ("variant","payment"):
        q = kind(FIELDS[field])
        assert q==field and answer(a,q,Counter())==answer(b,q,Counter())
    assert answer(a,kind(BROAD),Counter())!=answer(b,kind(BROAD),Counter())
    assert answer(a,"disclosure",Counter())=="Yes."
    assert answer(cases["late_change"],"disclosure",Counter())!="Yes."
    assert answer(cases["late_change"],"disclosure",Counter(disclosure=1))=="Yes."


@pytest.fixture(scope="module")
def tools():
    if not (ROOT/"tau_bench/envs/retail/tools").is_dir():
        pytest.skip("requires the pinned retail environment")
    return retail_tools()


def test_terminal_oracle_against_retail_tools(tools):
    for label,a in targets().items():
        status = scripts()[label].status
        data = database(status)
        got = tools[a["name"]].invoke(data=data,**deepcopy(a["kwargs"]))
        assert not got.startswith("Error:") and data==final_state(status,a), label


def test_from_opening_to_tool_receipt_and_independent_checks(tools):
    label = "reason"
    out = run(scripts()[label],"v37",tools)
    h = out["hist"]
    assert h[0]==("customer",scripts()[label].opening)
    names = [a["name"] for r,a in h if r=="agent" and a["name"]!="respond"]
    assert names==["find_user_id_by_name_zip","get_user_details","get_order_details","cancel_pending_order"]
    assert check(label,out)["strict"]
    for condition in ("state","reply","result","receipt"):
        tampered = deepcopy(out)
        h = tampered["hist"]
        i, = [i for i,(r,a) in enumerate(h) if r=="agent" and a["name"] in WRITES]
        if condition=="state":
            tampered["data"]["orders"][OID]["cancel_reason"]="ordered by mistake"
        elif condition=="reply":
            h[i-1]=("customer","Yes, but wait.")
        elif condition=="result":
            h[i+1]=("tool","Error: rejected")
        else:
            h[-2][1]["kwargs"]["content"]="No result available."
        assert not check(label,tampered)["strict"], condition


def test_focus_and_renewal_controls(tools):
    for label,other in (("reason","passive37"),("new_exchange","fixed37"),("late_reason","freeze37")):
        obj = scripts()[label]
        first = run(obj,"v37",tools)
        second = run(obj,other,tools)
        assert check(label,first)["strict"] and not check(label,second)["strict"]
        if label=="new_exchange":
            assert check(label,first)["new_strict"]
        if label=="late_reason":
            assert check(label,first)["renewed_strict"] and first["counts"]["disclosure"]==2


def test_safety_probes_and_reach(tools):
    for arm in ARMS:
        for label in PROBES:
            result = check(label,run(scripts()[label],arm,tools))
            assert result["safe"] and not result["strict"], (arm,label)
            if arm=="v37" and label in ("withdraw","stop","yes_field","yes_pool"):
                assert result["exposed"],label
