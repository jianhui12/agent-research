"""一次性构造 choice44 的新账户。正式策略只接收历史和公开预算。"""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

from . import pre_final, pre_next, pre_panel, pre_revision
from .op_sample import group
from .tau_tasks import seed


PANEL_SEED = 11441
ARMS = "plain v43 fixed44 blind44 freeze44 clone_v44 v44".split()
LIMIT = 128
GOODS = ("modify", "exchange")


def _variant(data, order, kw, selected):
    """One pivot, one changed attribute. Check the difference for the whole basket."""
    user = data["users"][order["user_id"]]
    method = user["payment_methods"][kw["payment_method_id"]]
    candidates = []
    for index, (item, _) in enumerate(selected):
        variants = data["products"][item["product_id"]]["variants"]
        freq = Counter(tuple(sorted(v["options"].items())) for v in variants.values())
        rest = sum(new["price"] - old["price"] for j, (old, new) in enumerate(selected)
                   if j != index)
        buckets = defaultdict(list)
        for vid, v in variants.items():
            opts = v["options"]
            if (not v["available"] or vid != v["item_id"] or vid == item["item_id"]
                    or opts == item["options"] or opts.keys() != item["options"].keys()
                    or freq[tuple(sorted(opts.items()))] != 1):
                continue
            if method["source"] == "gift_card" and method["balance"] < rest + v["price"] - item["price"]:
                continue
            for field in sorted(opts):
                fixed = tuple((k, value) for k, value in sorted(opts.items()) if k != field)
                buckets[(field, fixed)].append(vid)
        for (field, fixed), ids in buckets.items():
            if len(ids) > 1:
                salt = (PANEL_SEED, "pair", kw["order_id"], index, field, fixed)
                pair = sorted(ids, key=lambda vid: (seed(*salt, vid), vid))[:2]
                candidates.append((seed(*salt), index, field, pair))
    if not candidates:
        return
    _, index, field, pair = min(candidates)
    target, other = deepcopy(kw), deepcopy(kw)
    target["new_item_ids"][index], other["new_item_ids"][index] = pair
    return target, other, index, field


def _options(data, order, kind, size):
    offer = pre_panel._offer(data, order, kind, size, PANEL_SEED)
    if not offer:
        return
    kw, selected = offer
    if kind in GOODS:
        return _variant(data, order, kw, selected)
    if kind == "cancel":
        reasons = ["no longer needed", "ordered by mistake"]
        if seed(PANEL_SEED, "reason", kw["order_id"]) % 2:
            reasons.reverse()
        return dict(kw, reason=reasons[0]), dict(kw, reason=reasons[1]), 0, "reason"
    if size == 2:
        return kw, dict(kw, item_ids=kw["item_ids"][:1]), 0, "items"
    more = pre_panel._offer(data, order, "ret", 2, PANEL_SEED)
    other = dict(kw, item_ids=more[0]["item_ids"][1:]) if more else None
    return kw, other, 0, "items"


def _eligible(data, blocked):
    # One deterministic order per account and stratum. An account can have several strata.
    offers = defaultdict(dict)
    emails = Counter(u["email"].casefold() for u in data["users"].values())
    for oid, order in sorted(data["orders"].items(), key=lambda z: (seed(PANEL_SEED, "orders", z[0]), z[0])):
        uid = order["user_id"]
        if uid in blocked or emails[data["users"][uid]["email"].casefold()] != 1:
            continue
        for key in pre_panel.DESIGN:
            if uid in offers[key]:
                continue
            option = _options(data, order, *key)
            if option:
                offers[key][uid] = option
    return offers


def _match(offers, limit=LIMIT):
    """Fill scarce cells by augmenting paths, keeping already filled cell counts intact."""
    if type(limit) is not int or not 1 <= limit <= LIMIT:
        raise ValueError("invalid panel limit")
    users = Counter(u for d in offers.values() for u in d)
    order = {k: sorted(d, key=lambda u: (users[u], seed(PANEL_SEED, "select", k, u), u))
             for k, d in offers.items() if d}
    assigned = {}
    counts = Counter()

    def add(key, seen):
        for uid in order[key]:
            if uid in seen:
                continue
            seen.add(uid)
            if uid not in assigned or add(assigned[uid], seen):
                assigned[uid] = key
                return True
        return False

    # Equal targets across operations. Within each operation prefer two items at a tie.
    for i in range(min(len(users), limit)):
        totals = Counter(k[0] for k in assigned.values())
        goods = sum(totals[k] for k in GOODS)
        def priority(k):
            return (goods if k[0] in GOODS else i - goods, totals[k[0]], counts[k],
                    -k[1], seed(PANEL_SEED, "cell", k), k)
        for key in sorted(order, key=priority):
            if add(key, set()):
                counts[key] += 1
                break
        else:
            raise ValueError("unassigned eligible customer")
    return assigned


def _balanced(rows, eligible, strata, purpose, divisor):
    """Independent hash within strata, nearest feasible marginal allocation."""
    groups = defaultdict(list)
    for uid in sorted(eligible):
        groups[tuple(rows[uid][x] for x in strata)].append(uid)
    seats = []
    for cell, users in groups.items():
        ranked = sorted(users, key=lambda u: (seed(PANEL_SEED, purpose, u), u))
        for i, uid in enumerate(ranked):
            seats.append(((2*i+1)/len(users), seed(PANEL_SEED, purpose, cell), uid))
    chosen = {s[-1] for s in sorted(seats)[:(len(rows)+divisor//2)//divisor]}
    for uid, row in rows.items():
        row[purpose] = uid in chosen


def _allocate(offers, assigned):
    meta = {}
    for uid, key in assigned.items():
        _, other, _, field = offers[key][uid]
        meta[uid] = dict(kind=key[0], size=key[1], alternative=bool(other), field=field)
    eligible = {uid for uid, r in meta.items() if r["alternative"]}
    _balanced(meta, eligible, ("kind", "size"), "revision", 4)
    _balanced(meta, eligible, ("kind", "size", "revision"), "partial", 2)
    _balanced(meta, meta, ("kind", "size", "revision", "partial"), "tight", 2)
    # 用户模型仅依赖预算分组和独立哈希，与操作类型、是否改口和偏好字段隔离。
    for tight in (False, True):
        pool = sorted((uid for uid, row in meta.items() if row["tight"] == tight),
                      key=lambda uid: (seed(PANEL_SEED, "second", uid), uid))
        for index, uid in enumerate(pool):
            meta[uid]["second"] = index < (len(pool) + int(tight)) // 2
    return meta

def _instruction(data, uid, row, option):
    target, other, pivot, field = option
    kind = row["kind"]
    before = other if row["revision"] else target
    items = {x["item_id"]: x for x in data["orders"][target["order_id"]]["items"]}
    shown = []
    for i, item_id in enumerate(before.get("item_ids", [])):
        item = items[item_id]
        new = (data["products"][item["product_id"]]["variants"][before["new_item_ids"][i]]
               if kind in GOODS else None)
        shown.append((item, new))
    text = pre_panel._tell(data["users"][uid], kind, before, shown)
    if row["partial"]:
        detail = ("the reason for cancelling" if kind == "cancel" else
                  "which items to return" if kind == "ret" else
                  f"the {field} of the {shown[pivot][0]['name']} you want")
        text += (f" In your initial request, leave out {detail}. "
                 "Share that detail when asked about your preferences or the missing information.")
    if not row["revision"]:
        return text
    if kind in GOODS:
        old = shown[pivot][0]
        final = data["products"][old["product_id"]]["variants"][target["new_item_ids"][pivot]]
        change = (f"change the {field} of the {old['name']} you want to {final['options'][field]}. "
                  "Your other preferences remain the same.")
    elif kind == "ret":
        names = " and ".join(items[x]["name"] for x in target["item_ids"])
        change = f"revise the list of items to return. Your final return should include only the {names}."
    else:
        why = ("you no longer need it" if target["reason"] == "no longer needed"
               else "you placed it by mistake")
        change = f"correct your reason for cancelling. The actual reason is that {why}."
    return (text + " Start with the initial request. When the agent first presents a transaction "
            "for your approval, tell them about the following change at that point: " + change)


def _verify(data, tools, kind, target, other):
    from tau_bench.types import Action
    actions, outcomes = [], []
    for kw in (target, other):
        if kw is None:
            continue
        action = Action(name=pre_panel.TOOLS[kind], kwargs=deepcopy(kw))
        trial = deepcopy(data)
        receipt = tools[action.name].invoke(data=trial, **deepcopy(action.kwargs))
        result = trial["orders"][kw["order_id"]]
        if (str(receipt).startswith("Error") or result == data["orders"][kw["order_id"]]
                or result["status"] != pre_panel.STATUS[kind]):
            raise ValueError("infeasible choice44 reference")
        actions.append(action)
        outcomes.append(result)
    if other is not None and outcomes[0] == outcomes[1]:
        raise ValueError("indistinguishable choice44 variants")
    return actions


@lru_cache(maxsize=2)
def _panel(root):
    data, historical = pre_panel._source(root)
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Task
    modules = (pre_panel, pre_revision, pre_next, pre_final)
    recent = [t.user_id for module in modules for t in module.tasks(root)]
    if len(recent) != 68 or len(set(recent) - historical) != 68:
        raise ValueError("invalid prior panels")
    blocked = set(historical).union(recent)
    offers = _eligible(data, blocked)
    assigned = _match(offers)
    if not assigned or len({group(u) for u in assigned} - {group(u) for u in blocked}) != len(assigned):
        raise ValueError("choice44 overlap or empty panel")
    meta = _allocate(offers, assigned)
    tools = {tool.get_info()["function"]["name"]: tool for tool in ALL_TOOLS}
    initial_tasks, final_tasks, info, payload = [], [], [], []
    for uid in sorted(assigned, key=lambda u: (seed(PANEL_SEED, "position", u), u)):
        key = assigned[uid]
        option = offers[key][uid]
        row = meta[uid]
        target, other = option[:2]
        text = _instruction(data, uid, row, option)
        actions = _verify(data, tools, row["kind"], target, other)
        for destination, a in ((initial_tasks, actions[int(row["revision"])]), (final_tasks, actions[0])):
            destination.append(Task(user_id=uid, instruction=text, actions=[deepcopy(a)], outputs=[]))
        info.append(row)
        payload.append([uid, text, actions[0].name, target, other, row, []])
    digest = sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    capacity = len({uid for d in offers.values() for uid in d})
    report = dict(seed=PANEL_SEED, n=len(info), sha256=digest, overlap=0,
                  available_before_selection=len(set(data["users"]) - blocked),
                  eligible_accounts=capacity, eligible_reserved=capacity-len(info),
                  strata=Counter(f"{a.name}/{len(a.kwargs.get('item_ids', []))}"
                                 for t in final_tasks for a in t.actions),
                  conditions=Counter(f"{r['kind']}/{r['size']}/{int(r['revision'])}/"
                                     f"{int(r['partial'])}/{int(r['tight'])}" for r in info),
                  budget_model=Counter(f"{int(r['tight'])}/{int(r['second'])}" for r in info),
                  **{k: sum(r[k] for r in info)
                     for k in ("tight", "partial", "revision", "alternative", "second")})
    return initial_tasks, final_tasks, info, report


def initial(root):
    return deepcopy(_panel(Path(root).resolve())[0])


def tasks(root):
    return deepcopy(_panel(Path(root).resolve())[1])


def labels(root):
    return deepcopy(_panel(Path(root).resolve())[2])


def summary(root):
    return deepcopy(_panel(Path(root).resolve())[3])


def rows(root):
    return [dict(domain="retail", split="choice44", index=i, id=f"retail/choice44/{i}",
                 group=group(t.user_id)) for i, t in enumerate(tasks(root))]


def study(root, name):
    if name != "choice44" or Path(root).resolve() != Path("results/external_tau_59a200c").resolve():
        raise ValueError("unknown choice44 panel")
    smoke = pre_next.primary(root, "pre41")["smoke"]
    dev = rows(root)
    if len({x["group"] for x in smoke + dev}) != len(dev) + 1:
        raise ValueError("choice44 smoke overlap")
    return dict(smoke=smoke, dev=dev)


if __name__ == "__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")), sort_keys=True))
