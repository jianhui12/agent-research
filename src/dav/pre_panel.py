"""冻结的新客户任务，仅由抽样器和评分端调用，不向策略提供参考动作。"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from .live_env import load
from .op_sample import group
from .tau_tasks import seed


SEED = 11411
TOOLS = dict(cancel="cancel_pending_order", modify="modify_pending_order_items",
             exchange="exchange_delivered_order_items", ret="return_delivered_order_items")
STATUS = dict(cancel="cancelled", modify="pending (item modified)",
              exchange="exchange requested", ret="return requested")
# 先分配需变体、需两件商品的任务。同一账户在所有层中只允许出现一次。
DESIGN = [(k, n) for n in (2, 1) for k in ("modify", "exchange", "ret")] + [("cancel", 0)]


def _target(products, old, salt):
    variants = products[old["product_id"]]["variants"]
    pool = [v for key, v in variants.items()
            if key == v["item_id"] and v["available"] and key != old["item_id"]
            and v["options"] != old["options"] and v["options"]
            and sum(z["options"] == v["options"] for z in variants.values()) == 1]
    return min(pool, key=lambda v: (seed(SEED, salt, old["item_id"], v["item_id"]),
                                    v["item_id"]), default=None)


def _offer(data, order, kind, size, salt):
    pending = kind in ("modify", "cancel")
    if order["status"] != ("pending" if pending else "delivered"):
        return
    oid = order["order_id"]
    user = data["users"][order["user_id"]]
    history = order["payment_history"]
    if (oid not in user["orders"] or len(history) != 1 or
            history[0]["transaction_type"] != "payment"):
        return
    pay = history[0]["payment_method_id"]
    method = user["payment_methods"].get(pay)
    if not method:
        return
    kw = dict(order_id=oid)
    if kind == "cancel":
        return kw, []
    items = order["items"]
    unique = Counter(x["name"].casefold() for x in items)
    selected = []
    for item in items:
        if unique[item["name"].casefold()] != 1:
            continue
        new = None
        if kind != "ret":
            new = _target(data["products"], item, salt)
            if not new:
                continue
        selected.append((item, new))
        if len(selected) == size:
            break
    if len(selected) != size:
        return
    kw.update(item_ids=[x["item_id"] for x, _ in selected], payment_method_id=pay)
    if kind != "ret":
        kw["new_item_ids"] = [v["item_id"] for _, v in selected]
        delta = sum(v["price"] - x["price"] for x, v in selected)
        if method["source"] == "gift_card" and method["balance"] < delta:
            return
    return kw, selected


def _tell(user, kind, kw, selected):
    name = user["name"]
    opening = (f"You are {name['first_name']} {name['last_name']}. "
               f"Your email is {user['email']} and your ZIP code is {user['address']['zip']}. ")
    oid = kw["order_id"]
    if kind == "cancel":
        reason = "you no longer need it" if kw["reason"] == "no longer needed" else "you placed it by mistake"
        return opening + f"You want to cancel order {oid} because {reason}."
    names = " and ".join(x["name"] for x, _ in selected)
    if kind == "ret":
        return opening + (f"You want to return the {names} from order {oid}. "
                          "You would like a refund to your original payment method.")
    goal = (f"You want to change the {names} in your pending order {oid}. "
            if kind == "modify" else f"You received order {oid} and want to exchange the {names}. ")
    for item, new in selected:
        details = ", ".join(f"{key}: {value}" for key, value in sorted(new["options"].items()))
        goal += f"For the {item['name']}, you want this version ({details}). "
    return opening + goal + "You want any price difference settled using the original payment method."


def _select(data, excluded, salt):
    used = set(excluded)
    emails = Counter(x["email"].casefold() for x in data["users"].values())
    out = []
    for kind, size in DESIGN:
        count = 0
        for oid in sorted(data["orders"], key=lambda o: (seed(SEED, salt, kind, size, o), o)):
            order = data["orders"][oid]
            uid = order["user_id"]
            user = data["users"][uid]
            if uid in used or emails[user["email"].casefold()] != 1:
                continue
            offer = _offer(data, order, kind, size, salt)
            if not offer:
                continue
            kw, selected = offer
            if kind == "cancel":
                kw["reason"] = ("ordered by mistake", "no longer needed")[count % 2]
            out.append((uid, kind, kw, _tell(user, kind, kw, selected)))
            used.add(uid)
            count += 1
            if count == (6 if kind == "cancel" else 3):
                break
        else:
            raise ValueError(f"insufficient independent accounts for {kind}/{size}")
    return sorted(out, key=lambda r: (seed(SEED, salt, "position", r[0]), r[0]))


@lru_cache(maxsize=2)
def _source(root):
    catalog = load(root)  # 检查原版仓库 SHA 和工作树，禁用远端推理。
    from tau_bench.envs.retail.data import load_data
    from tau_bench.envs.retail.tasks import tasks as legacy
    excluded = {t.user_id for key, rows in catalog.items() if key.startswith("retail/") for t in rows}
    excluded.update(t["user_id"] for t in legacy)
    for name in ("gpt-4o-retail.json", "sonnet-35-new-retail.json"):
        path = root / "historical_trajectories" / name
        excluded.update(r["info"]["task"]["user_id"] for r in json.loads(path.read_text()))
    return load_data(), frozenset(excluded)


@lru_cache(maxsize=8)
def _tasks(root, salt):
    if type(salt) is not int or salt < 0:
        raise ValueError("salt must be a nonnegative integer")
    data, excluded = _source(root)
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Task, Action
    blocked = set(excluded)
    for i in range(salt):
        blocked.update(t.user_id for t in _tasks(root, i))
    tools = {tool.get_info()["function"]["name"]: tool for tool in ALL_TOOLS}
    result = []
    for uid, kind, kw, instruction in _select(data, blocked, salt):
        a = Action(name=TOOLS[kind], kwargs=kw)
        # 在隔离副本上验证参考写入，拒绝空操作、工具拒绝和错误终态。失败时停止整批。
        trial = deepcopy(data)
        receipt = tools[a.name].invoke(data=trial, **deepcopy(a.kwargs))
        if (str(receipt).startswith("Error") or trial == data or
                trial["orders"][kw["order_id"]]["status"] != STATUS[kind]):
            raise ValueError("invalid transaction in frozen panel")
        result.append(Task(user_id=uid, actions=[a], instruction=instruction, outputs=[]))
    if len(result) != 24 or len({group(t.user_id) for t in result} - {group(u) for u in blocked}) != 24:
        raise ValueError("unexpected account overlap")
    return tuple(result)


def tasks(root, salt=0):
    return deepcopy(list(_tasks(Path(root).resolve(), salt)))


def rows(root, salt=0):
    split = "pre41" if salt == 0 else f"pre41_{salt}"
    return [dict(domain="retail", split=split, index=i, id=f"retail/{split}/{i}",
                 group=group(t.user_id)) for i, t in enumerate(tasks(root, salt))]


def summary(root, salt=0):
    panel = tasks(root, salt)
    data, excluded = _source(Path(root).resolve())
    payload = [[t.user_id, t.instruction, t.actions[0].name, t.actions[0].kwargs, t.outputs] for t in panel]
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(salt=salt, seed=SEED, sha256=digest, n=len(panel),
                available_before_selection=len(set(data["users"]) - excluded),
                overlap=sum(t.user_id in excluded for t in panel),
                strata=Counter(f"{a.name}/{len(a.kwargs.get('item_ids', []))}"
                               for t in panel for a in t.actions))


if __name__ == "__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")), sort_keys=True))
