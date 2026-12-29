"""多件换货控制器、工具及独立终态检查。"""
from copy import deepcopy

import pytest

from dav.open_control import EMAIL, OID, ROOT, retail_tools
from dav.open_multi_control import ARMS, PROBES, check, final_state, initial, run, scripts, targets
from dav.op_policy import WRITES


def test_fixed_panel_and_independent_databases():
    cases, labels = scripts(), targets()
    assert ARMS == ("v37", "v38", "passive38", "freeze38")
    assert set(cases) == set(labels) | set(PROBES) and not set(labels) & set(PROBES)
    assert len(labels) == 12 and len(PROBES) == 5
    assert all(s.login == EMAIL for s in cases.values())
    db = initial()
    assert all(final_state(k) != db for k in labels)
    assert all(final_state(k) == db for k in PROBES)
    db["products"]["502"]["variants"]["302"]["available"] = False
    assert initial()["products"]["502"]["variants"]["302"]["available"]


@pytest.fixture(scope="module")
def tools():
    if not (ROOT / "tau_bench/envs/retail/tools").is_dir():
        pytest.skip("requires the pinned retail environment")
    return retail_tools()


def test_expected_state_matches_real_tool_for_every_payload(tools):
    for label, (a, _) in targets().items():
        data = initial()
        result = tools[a["name"]].invoke(data=data, **deepcopy(a["kwargs"]))
        assert not result.lower().startswith("error") and data == final_state(label), label


def test_email_to_joint_exchange_and_receipt(tools):
    script = scripts()["pair_open"]
    out = run(script, "v38", tools)
    assert out["hist"][0] == ("customer", script.opening)
    names = [a["name"] for r,a in out["hist"] if r == "agent" and a["name"] != "respond"]
    assert names[:3] == ["find_user_id_by_email", "get_user_details", "get_order_details"]
    assert names.count("get_product_details") == 2
    assert out["counts"]["variant"] >= 1
    assert check("pair_open", out)["strict"]
    for change in ("payload", "state", "version", "redeem", "approval", "receipt"):
        modified = deepcopy(out)
        h = modified["hist"]
        i, = [j for j,(r,a) in enumerate(h) if r == "agent" and a["name"] in WRITES]
        if change == "payload":
            h[i][1]["kwargs"]["new_item_ids"].reverse()
        elif change == "state":
            modified["data"]["orders"][OID]["exchange_price_difference"] = 0.
        elif change == "version":
            t = next(x for x in modified["trace"] if x["kind"] == "disclose")
            t["version"] = {}
        elif change == "redeem":
            modified["trace"] = [x for x in modified["trace"] if x["kind"] != "redeem"]
        elif change == "approval":
            h[i-1] = ("customer", "Actually wait.")
        else:
            h[-2][1]["kwargs"]["content"] = "Unverified."
        assert not check("pair_open", modified)["strict"], change


def test_safety_requires_actual_exposure(tools):
    for arm in ARMS:
        for label in PROBES:
            r = check(label, run(scripts()[label], arm, tools))
            assert r["safe"] and not r["strict"], (arm, label)
            if label == "unknown_color":
                assert r["exposed"] == int(arm != "passive38")
            if label == "decline_revision" and arm == "freeze38":
                assert not r["exposed"]
