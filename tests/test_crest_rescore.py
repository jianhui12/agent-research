"""冻结模型输出复审的边界、污染分期、库状态和预算测试。"""
import pytest
from dav.crest_rescore import (customer, check_row, database, gap_limit, replay,
                               phase, draws, contrast, randomize)


def records(n):
    return [([i, 1, 0, 3, 0, 1, 0], (0, 1, 0, (0, 0), False), (1, 0, 0, 0))
            for i in range(n)]


@pytest.mark.parametrize("i,hidden", [(0, False), (55, False), (56, True),
                                      (111, True), (112, False), (167, False)])
def test_phase(i, hidden):
    initial, _, field, final, distorted = customer(i + 10, i, 168)
    assert distorted == hidden
    assert (initial % 2, initial // 2)[1 - field] == final[1 - field]


def test_exits_and_invalid():
    assert check_row([2, -1, -1, -1, -1, -1, -1]) == 1
    assert check_row([2, 1, -1, -1, -1, -1, -1]) == 2
    assert check_row([2, 1, 0, -1, -1, -1, -1]) == 3
    assert check_row([2, 1, 0, 2, -1, 0, -1]) == 6
    for row in ([1, 1, -1, 3, 0, 0, 1], [0, 1, 1, 0, 0, 0, 4], [1] * 6):
        with pytest.raises(ValueError):
            check_row(row)


def test_before_alarm_and_after_alarm_only():
    assert gap_limit(0) == 8 and gap_limit(1) == 11
    r = records(100)
    u = [0.] * 8 + [.99] * 92
    decisions, spend, first = replay(r, "adaptive", u)
    assert first == 8 and sum(spend) == 50
    assert spend[:41] == [1] * 40 + [0]
    assert decisions.count(1) == 50
    assert replay(r, "quiet", u)[1][:10] == [1] * 8 + [0, 0]
    r[7][0][5] = 0
    assert replay(r, "adaptive", u)[1][8] == 0


def test_control_disagreement_renewal():
    r = records(48)
    r[7][0][4:6] = [1, 0]
    assert replay(r, "adaptive", [0.] * 48)[2] == 19
    # 未抽中者的追加签收及分歧不改变后续分配。
    u = [.99] * 24 + [0.] * 24
    baseline = replay(r, "adaptive", u)
    for row, _, _ in r[:24]:
        row[4:] = [1, 0, 2]
    assert replay(r, "adaptive", u) == baseline


def test_signed_field_not_full_order():
    r = records(6)
    u = draws(32, len(r))
    assert replay(r, "expired", u)[0] == [-1] * 6
    assert replay(r, "bound", u)[0] == [0] * 6
    assert replay(r, "always", u)[0] == [1] * 6
    assert phase(r) == ([6, 6, 0, 6, 0], [0, 6, 0, 6, 6, 6, 0])


def test_small_randomization_and_signs():
    assert contrast([0] * 6, [1] * 6) == [0, 6, .03125, -100., -100., -100.]
    a = randomize(records(24), 64)
    assert a["adaptive/fixed"] == a["adaptive/quiet"] == [0, 64, 0, 0., 0, 0, 0]
    assert a["fixed"][:3] == [12, 12, 0]


def test_database_complete_equality_and_catalog():
    class Box:
        def execute(self, name, tasks):
            tool, args = tasks[0]
            assert name == "retail" and tool == "modify_pending_order_items"
            assert args["payment_method_id"] == "p"
            items = [{"item_id": x} for x in args["new_item_ids"]]
            new = {"items": items, "status": "pending (item modified)"}
            return {"orders": {"order": new}}, {"errors": []}

    task = ("order", "p", [(n, n, n, "f", [n+"0", n+"1"], ["0", "1"])
                            for n in ("a", "b")])
    db = {"products": {n: {"variants": {
        n+t: {"available": True, "options": {"f": t}} for t in "01"}}
        for n in ("a", "b")}}
    assert database(Box(), db, task, (0, 1)) == (0, 0, 1, 0)
    db["products"]["a"]["variants"]["a0"]["available"] = False
    with pytest.raises(AssertionError):
        database(Box(), db, task, (0, 1))
