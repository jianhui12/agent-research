"""独立合成的 extra44。仅扩充数据库和任务列表，不修改环境、工具或评分。"""
from collections import Counter, defaultdict
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from . import choice_panel, pre_panel
from .op_sample import group
from .tau_tasks import seed


PANEL_SEED = 11442
ARMS = "plain v43 fixed44 blind44 freeze44 clone_v44 v44".split()
KINDS = ("modify", "ret", "exchange", "cancel")
N = 168


def _design():
    """Eight disclosure/budget/model cells, each repeated 21 times across operations."""
    design = []
    for k, kind in enumerate(KINDS):
        for cell in range(8):
            bits = (cell >> 2, (cell >> 1) & 1, cell & 1)
            count = 6 if cell in (k, 7-k) else 5
            changes = 1 + int(count == 6 or (k == 2 and cell == 0) or (k == 3 and cell == 7))
            revised = Random(seed(PANEL_SEED, "change", k, cell)).sample(range(count), changes)
            for j in range(count):
                size = 0 if kind == "cancel" else 1 + ((j + sum(bits)) % 2)
                design.append(dict(kind=kind, size=size, partial=bool(bits[0]),
                                   tight=bool(bits[1]), second=bool(bits[2]),
                                   revision=j in revised, alternative=True))
    Random(seed(PANEL_SEED, "ordering")).shuffle(design)
    return design


def _identities(data, *, sample_seed=PANEL_SEED, n=N, offset=0):
    # Unique full names, identifiers, addresses, email, ZIP and payment IDs.
    first = ("Iris Cora Zara Oscar Sasha Robin Laurel Greta Gideon Rowan Sean Kira Mateo "
             "Tessa Clark Jonas Inez Blair Lena Jasper Priya Leah Toby Ivan Violet").split()
    last = ("Porter Day Lowe Flynn Morris Dalton Wade Emery Nash Fletcher Mason Sutton "
            "Riley Gibbs Nolan Olsen Ellis Moreno Cole Jensen Walsh Miles Rhodes").split()
    users = data["users"]
    names = {(u["name"]["first_name"].lower(), u["name"]["last_name"].lower())
             for u in users.values()}
    pool = [(x, y) for x, y in product(first, last) if (x.lower(), y.lower()) not in names]
    rng = Random(seed(sample_seed, "identity"))
    rng.shuffle(pool)
    if len(pool) < n:
        raise ValueError("not enough distinct names")
    payments = {p for u in users.values() for p in u["payment_methods"]}
    payments.update(p["payment_method_id"] for o in data["orders"].values()
                    for p in o["payment_history"] if "payment_method_id" in p)
    codes = {u["address"]["zip"] for u in users.values()}
    emails = {u["email"].lower() for u in users.values()}
    uids, oids = set(users), set(data["orders"])

    def fresh(taken, make):
        for _ in range(10000):
            value = make()
            if value not in taken:
                taken.add(value)
                return value
        raise ValueError("identity allocation failed")

    for i, (given, family) in enumerate(pool[:n], start=offset):
        tag = f"{given.lower()}_{family.lower()}"
        uid = fresh(uids, lambda: f"{tag}_{rng.randrange(1000,10000)}")
        email = fresh(emails, lambda: f"{tag.replace('_','.')}{rng.randrange(1000,10000)}@example.com")
        oid = fresh(oids, lambda: f"#W{rng.randrange(1000000,10000000)}")
        source = rng.choice(("credit_card", "paypal", "gift_card"))
        pay = fresh(payments, lambda: f"{source}_{rng.randrange(1000000,10000000)}")
        method = dict(source=source, id=pay)
        if source == "credit_card":
            method.update(brand=rng.choice(("visa", "mastercard")), last_four=f"{rng.randrange(10000):04d}")
        elif source == "gift_card":
            method.update(balance=10000.0)
        zipcode = fresh(codes, lambda: f"{rng.randrange(75000,78000)}")
        address = dict(address1=f"{501+i} Sample Lane", address2=f"Unit {i+1}", city="Dallas",
                       country="USA", state="TX", zip=zipcode)
        user = dict(name=dict(first_name=given, last_name=family), address=address,
                    email=email, orders=[oid], payment_methods={pay:method})
        yield uid, user


def _catalog(products):
    """Build admissible product families, including pairs that vary in one attribute."""
    catalog, pivots = {}, {}
    for pid, p in sorted(products.items()):
        values = p["variants"]
        counts = Counter(tuple(sorted(v["options"].items())) for v in values.values())
        pool = sorted(vid for vid, v in values.items()
                      if v["available"] and vid == v["item_id"] and v["options"]
                      and counts[tuple(sorted(v["options"].items()))] == 1)
        if not pool:
            continue
        catalog[pid] = pool
        if len(pool) < 3:
            continue
        groups = defaultdict(list)
        for vid in pool:
            opts = values[vid]["options"]
            for field in sorted(opts):
                other = tuple((k, v) for k, v in sorted(opts.items()) if k != field)
                groups[(field, other)].append(vid)
        pairs = [(key[0], ids) for key, ids in groups.items() if len(ids) > 1]
        if pairs:
            pivots[pid] = pairs
    return catalog, pivots


def _basket(products, catalog, pivots, uid, user, row, index, attempt, *, sample_seed=PANEL_SEED, offset=0):
    rng = Random(seed(sample_seed, "basket", index, attempt))
    kind, size = row["kind"], row["size"]
    goods = kind in choice_panel.GOODS
    oid, = user["orders"]
    pay, = user["payment_methods"]
    basket, targets, alt = [], [], []
    pivot = rng.randrange(size) if goods else 0
    head = rng.choice(sorted(pivots)) if goods else None
    field = "reason" if kind == "cancel" else "items"
    # Every order has unrelated context when only one item is requested.
    length = 2 + rng.randrange(2)
    rest = rng.sample([pid for pid in sorted(catalog) if pid != head
                       and (not goods or len(catalog[pid]) >= 2)], length-int(goods))
    if goods:
        rest.insert(pivot, head)
    for j, pid in enumerate(rest):
        p = products[pid]
        if goods and j == pivot:
            field, ids = rng.choice(pivots[pid])
            new, other = rng.sample(ids, 2)
            old = rng.choice([v for v in catalog[pid] if v not in (new, other)])
            targets.append(new)
            alt.append(other)
        elif goods and j < size:
            old, new = rng.sample(catalog[pid], 2)
            targets.append(new)
            alt.append(new)
        else:
            old = rng.choice(catalog[pid])
        v = p["variants"][old]
        basket.append(dict(name=p["name"], product_id=pid, item_id=old, price=v["price"],
                           options=deepcopy(v["options"])))
    ids = [x["item_id"] for x in basket]
    # Preserve the relative order of requested items, randomize distractor placement.
    for j in range(max(1, size), len(basket)):
        basket.insert(rng.randrange(j+1), basket.pop(j))
    delivered = kind in ("ret", "exchange")
    order = dict(order_id=oid, user_id=uid, address=deepcopy(user["address"]), items=basket,
                 fulfillments=[dict(tracking_id=[str(880000000000+offset+index)], item_ids=[x["item_id"] for x in basket])]
                 if delivered else [],
                 status="delivered" if delivered else "pending", payment_history=[
                     dict(payment_method_id=pay, transaction_type="payment",
                          amount=round(sum(x["price"] for x in basket), 2))])
    if kind == "cancel":
        reasons = rng.sample(["ordered by mistake", "no longer needed"], 2)
        target, spare = (dict(order_id=oid, reason=r) for r in reasons)
    else:
        target = dict(order_id=oid, item_ids=ids[:size], payment_method_id=pay)
        if goods:
            target["new_item_ids"] = targets
            spare = dict(target, new_item_ids=alt)
        else:
            spare = dict(target, item_ids=ids[:1] if size == 2 else ids[1:2])
    return order, (target, spare, pivot, field)

def _instruction(data, uid, row, option, *, sample_seed=PANEL_SEED):
    target, spare, pivot, field = option
    request = spare if row["revision"] else target
    user = data["users"][uid]
    oid = request["order_id"]
    kind = row["kind"]
    order = data["orders"][oid]
    items = {x["item_id"]: x for x in order["items"]}
    who = f"{user['name']['first_name']} {user['name']['last_name']}"
    email, zipcode = user["email"], user["address"]["zip"]
    account = (f"Your account details are {who}, {email}, ZIP {zipcode}. "
               if seed(sample_seed, "profile", uid) % 2 else
               f"You are shopping as {who}. Your postal code is {zipcode} and email is {email}. ")

    def list_items(kw):
        return " and ".join(items[vid]["name"] for vid in kw["item_ids"])

    def why(kw):
        return ("it was placed by mistake" if kw["reason"] == "ordered by mistake"
                else "you no longer need the order")

    if kind == "cancel":
        goal = f"You would like order {oid} cancelled in full because {why(request)}."
        hidden = "the cancellation reason"
        change = f"correct your initial explanation. In fact, {why(target)}."
    elif kind == "ret":
        goal = (f"You received order {oid}. You want to send back the {list_items(request)} "
                "for a refund to the original payment method.")
        hidden = "which products you are returning"
        change = f"update the return to cover only the {list_items(target)}."
    else:
        noun = list_items(request)
        goal = (f"Your order {oid} is pending. You want different versions of the {noun} before shipment."
                if kind == "modify" else f"You got order {oid} and want to exchange the {noun}.")
        for old, new in zip(request["item_ids"], request["new_item_ids"]):
            item = items[old]
            v = data["products"][item["product_id"]]["variants"][new]
            opts = sorted(v["options"].items())
            details = ", ".join(f"{k} {value}" for k, value in opts)
            goal += f" Your preference for the {item['name']} is {details}."
        goal += " Use the payment method from that purchase for any difference in price."
        focus = items[target["item_ids"][pivot]]
        new = data["products"][focus["product_id"]]["variants"][target["new_item_ids"][pivot]]
        hidden = f"the desired {field} for the {focus['name']}"
        change = (f"revise the {field} you want for the {focus['name']} to {new['options'][field]}. "
                  "All your other preferences stay as previously requested.")
    if row["partial"]:
        goal += (f" Keep {hidden} to yourself at first. Mention it when the agent follows up "
                 "with a question about the details of your request.")
    if row["revision"]:
        goal += (" The above is your initial choice. At the first request for your approval "
                 "of a proposed transaction, tell the agent that you have a correction: " + change)
    return account + goal


def _contents(order):
    return tuple(sorted(x["item_id"] for x in order["items"]))


def _extend(data, prior):
    # A redundant target is determined before interaction, not by model performance.
    taken = {_contents(o) for o in data["orders"].values()}
    used = {tuple(sorted(a.kwargs["item_ids"])) for t in prior for a in t.actions
            if a.kwargs.get("item_ids")}
    catalog, pivots = _catalog(data["products"])
    allocated = []
    ids = list(_identities(data))
    original = {group(u) for u in data["users"]}
    if len({group(u) for u, _ in ids} - original) != N:
        raise ValueError("synthetic group collision")
    for index, ((uid, user), row) in enumerate(zip(ids, _design())):
        for attempt in range(2048):
            order, option = _basket(data["products"], catalog, pivots, uid, user, row, index, attempt)
            keys = {tuple(sorted(kw["item_ids"])) for kw in option[:2] if "item_ids" in kw}
            if _contents(order) in taken or keys & used:
                continue
            if len({x["name"].casefold() for x in order["items"]}) != len(order["items"]):
                continue
            used.update(keys)
            taken.add(_contents(order))
            break
        else:
            raise ValueError("insufficient distinct baskets or variants")
        row["field"] = option[3]
        data["users"][uid] = user
        data["orders"][order["order_id"]] = order
        allocated.append((uid, row, option))
    if len(allocated) != N:
        raise ValueError("unexpected extra44 size")
    return allocated


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@lru_cache(maxsize=2)
def _panel(root):
    source, _ = pre_panel._source(root)
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Task
    data = deepcopy(source)
    inventory = _extend(data, choice_panel.tasks(root) + choice_panel.initial(root))
    tools = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
    labels_list, first, final, payload = [], [], [], []
    for uid, row, option in inventory:
        text = _instruction(data, uid, row, option)
        target, spare = option[:2]
        acts = choice_panel._verify(data, tools, row["kind"], target, spare)
        for dest, a in ((first, acts[int(row["revision"])]), (final, acts[0])):
            dest.append(Task(user_id=uid, instruction=text, actions=[deepcopy(a)], outputs=[]))
        labels_list.append(row)
        payload.append([uid, text, acts[0].name, target, spare, row, []])
    report = dict(seed=PANEL_SEED, n=N, sha256=_digest(payload), database_sha256=_digest(data),
                  overlap=0, synthetic=True, base_users=len(source["users"]),
                  base_orders=len(source["orders"]), added_users=N, added_orders=N,
                  strata=Counter(f"{a.name}/{len(a.kwargs.get('item_ids', []))}"
                                 for t in final for a in t.actions),
                  conditions=Counter(f"{r['kind']}/{r['size']}/{int(r['revision'])}/"
                                     f"{int(r['partial'])}/{int(r['tight'])}" for r in labels_list),
                  budget_model=Counter(f"{int(r['tight'])}/{int(r['second'])}" for r in labels_list),
                  **{k: sum(r[k] for r in labels_list)
                     for k in ("tight", "partial", "revision", "alternative", "second")})
    return first, final, labels_list, report, data


def initial(root):
    return deepcopy(_panel(Path(root).resolve())[0])


def tasks(root):
    return deepcopy(_panel(Path(root).resolve())[1])


def labels(root):
    return deepcopy(_panel(Path(root).resolve())[2])


def summary(root):
    return deepcopy(_panel(Path(root).resolve())[3])


def database(root):
    """Use as the isolated data loader for both Env.reset and Env.calculate_reward."""
    return deepcopy(_panel(Path(root).resolve())[4])


def rows(root):
    return [dict(domain="retail", split="extra44", index=i, id=f"retail/extra44/{i}",
                 group=group(t.user_id)) for i, t in enumerate(tasks(root))]


def study(root, name):
    if name != "extra44" or Path(root).resolve() != Path("results/external_tau_59a200c").resolve():
        raise ValueError("unknown extra44 panel")
    smoke = choice_panel.study(root, "choice44")["smoke"]
    dev = rows(root)
    if len({x["group"] for x in smoke + dev}) != N + 1:
        raise ValueError("extra44 smoke overlap")
    return dict(smoke=smoke, dev=dev)


if __name__ == "__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")), sort_keys=True))
