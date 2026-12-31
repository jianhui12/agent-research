"""复核模块的小样本反例。只用内存替身，不依赖模型或服务器上的原始订单库。"""
import json
from dataclasses import replace

import pytest

from dav.recur_audit import (arm, bits, ceilings, classify, contrast, database,
                             expired, inspect, prompts, raw_cases, rebuild, replay,
                             selections)
from dav.recur_cases import cases


def first():
    return next(cases("dev"))


def answers(c):
    return [c.miss, c.first, c.mid, c.final, 2*c.field+bits(c.final)[c.field], 0, 1]


def fake(c, corrupt=False):
    def fn(data, order_id, item_ids, new_item_ids, payment_method_id):
        value = int(new_item_ids[0][1]) + 2*int(new_item_ids[1][1])
        data.update(database(c, value))
        if corrupt:
            data["users"][c.uid]["extra"] = 1
        return json.dumps(data["orders"][order_id])
    return fn


def test_split_invariants():
    assert len(raw_cases("dev")) == 8 and len(raw_cases("test")) == 384


def test_trace_and_invalid_choice():
    c = first()
    r = answers(c)
    assert prompts(c, r) == 7
    for j in range(3):
        assert prompts(c, r[:j]+[-1]*(7-j)) == j+1
    r[3] = r[5] = -1
    assert prompts(c, r) == 6
    r[5] = 0
    with pytest.raises(ValueError):
        prompts(c, r)
    r[1] = True
    with pytest.raises(ValueError):
        prompts(c, r)


def test_never_read_unpurchased():
    seen = []
    def sample(i):
        seen.append(i)
        return i in (2, 3)
    selected, fixed = selections(48, sample)
    assert len(selected) == len(fixed) == 24
    assert seen == sorted(selected)
    assert seen[:5] == [2, 3, 4, 7, 10]
    assert selections(48, lambda i: True)[0] == set(range(2, 26))
    assert selections(48, lambda i: False)[0] == set(
        [2, 5, 8, 11, 14] + list(range(16, 44, 2)) + list(range(43, 48)))


@pytest.mark.parametrize("code", range(4))
def test_standalone_reference(code):
    c = replace(first(), mid=code, final=code, field=1)
    r = answers(c)
    assert rebuild(r) == code and expired(c, r) == 1
    assert replay(fake(c), c, r, True, code) == 1
    state = database(c, code)["orders"]["#"+c.uid]
    price = sum(item["price"] for item in state["items"])
    assert state["payment_history"][0]["amount"] == abs(price-230)
    assert state["status"] == "pending (item modified)"
    with pytest.raises(ValueError, match="database or receipt"):
        replay(fake(c, corrupt=True), c, r, False, code)


def test_counterfactual_budget_bounds():
    assert ceilings([1, -1, 0, 0], 2, 2) == [1, 3, 2]
    assert ceilings([-1, 0], 2, 0) == [2, 2, 2]
    assert ceilings([1, 1], 0, 2) == [2, 2, 2]
    with pytest.raises(ValueError):
        ceilings([1], 0, 2)


def test_permission_when_incomplete():
    c = first()
    r = answers(c)
    r[4] = -1
    assert rebuild(r) == -1
    assert rebuild(r, (0, 1)) % 2 == 1
    r[:3] = [-1]*3
    assert rebuild(r, (0, 1)) == -1 and expired(c, r) == 0


def test_known_sign_flip_counts():
    assert contrast([0]*8)["p"] == 1
    assert contrast([1]*8)["p"] == 2/256
    assert contrast([-2, 1, 1])["p"] == 1


def test_partition_and_missed_distortion():
    c = replace(first(), mid=0, final=2, bad=1, field=1)
    r = answers(c)
    r[4] = 2
    a = arm()
    classify(a, c, r, False, 0, 0)
    assert a["errors"][3] == [1, 0, 0] and a["missed"] == 1
    classify(a, c, r, True, 3, 0)
    assert a["errors"][0] == [0, 1, 0] and a["paid"] == 1


def test_check_logged_schedule_and_status():
    c = first()
    logs = dict(calls=7, rows=[[answers(c), [0, 1], [0, 1]]])
    report = inspect(fake(c), [c], logs)
    assert report["stage"]["tool_calls"] == 4
    assert report["adaptive"]["out"] == [1, 0, 0]
    for bad in ([1, 1], [0, 0], [False, 1]):
        logs["rows"][0][2] = bad
        with pytest.raises(ValueError, match="schedule or score"):
            inspect(fake(c), [c], logs)
