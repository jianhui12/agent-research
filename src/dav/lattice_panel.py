"""lattice47 双件修改、换货面板。只供环境、抽样和离线审计调用。"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from random import Random

from . import choice_extra as extra, choice_fresh as fresh, choice_proof as proof
from . import choice_panel, pre_panel
from .op_sample import group
from .tau_tasks import seed


PANEL_SEED = 11471
N = 192
SPLIT = "lattice47"
ARMS = "plain v46 local47 noask47 freeze47 clone_v47 v47".split()
FACTORS = ("revision", "partial", "tight", "second")
OFFSET = extra.N + fresh.N + proof.N
ROOT = Path("results/external_tau_59a200c")
FROZEN = dict(
    proof.FROZEN,
    proof46_sha256="e675905822ddcfa1f5a3211adf5c29dd0850db77189dc38abd8f0cf199abc637",
    proof46_database_sha256="3ca67344498b1656331170a982f277ca8ae99ee8339e0c820dcf44df8f4ee99d",
)


def _design(*, kinds=choice_panel.GOODS, sample_seed=PANEL_SEED):
    if N % (16 * len(kinds)) or len(set(kinds)) != len(kinds):
        raise ValueError("unbalanced operation strata")
    rows = [dict(zip(FACTORS, bits), kind=kind, size=0 if kind == "cancel" else 2,
                 alternative=True)
            for kind in kinds for bits in product((False, True), repeat=4)
            for _ in range(N // (16 * len(kinds)))]
    Random(seed(sample_seed, "position")).shuffle(rows)
    return rows


def _append_history(source, excluded, used, hashes, data, inventory, split, sample_seed):
    """仅从静态定义重建排除集合，禁止把历史合成客户加载进新环境。"""
    payload = []
    blocked = set(used)
    for uid, row, option in inventory:
        target, spare = option[:2]
        blocked.update(fresh._targets(target) | fresh._targets(spare))
        text = extra._instruction(data, uid, row, option, sample_seed=sample_seed)
        payload.append([uid, text, pre_panel.TOOLS[row["kind"]], target, spare, row, []])
    merged = dict(source)
    for key in ("users", "orders"):
        merged[key] = {**excluded[key], **data[key]}
        if len(merged[key]) != len(excluded[key]) + len(inventory):
            raise ValueError("historical panels overlap")
    digests = dict(hashes)
    digests[split + "_sha256"] = extra._digest(payload)
    digests[split + "_database_sha256"] = extra._digest(data)
    return merged, blocked, digests


def _history(source, main, references):
    excluded, used, hashes = proof._history(source, main, references)
    data, inventory = proof._generate(source, excluded, used)
    return _append_history(source, excluded, used, hashes, data, inventory,
                           "proof46", proof.PANEL_SEED)


def _check_frozen(hashes):
    proof._check_frozen({key: hashes.get(key) for key in proof.FROZEN})
    if hashes != FROZEN:
        raise ValueError("proof46 frozen definitions changed")


def _identities(excluded, *, sample_seed=PANEL_SEED, offset=OFFSET):
    """保留历史账户字段与支付类型分布，扩充姓名池，避免组合耗尽。"""
    first = ("Ada Nina Miles Devon Edith Carson Vivian Vera Rafael Zoe Elliot Rita "
             "Trevor Quinn Tyler Simon Naomi Bianca Lance Evelyn Calvin Olive Hugo "
             "Abel Lydia Marina Gina Owen Hector Alan Julia Edwin Diana Elise Colin "
             "Yara Aurora Ruth Ezra Marcus Astrid Andre Nora Hazel Bryce Elena Mae").split()
    last = ("Gordon Riley Green West Chandler Holden Evans Price Tate Dale Moon Campbell "
            "Reyes Clarke Bell Walsh Scott Hughes Gomez Peters Perry Daniels Cook "
            "Howard Chase Wheeler Khan Chan Li Russell Turner Torres Boyd Francis "
            "Vega Watts Carter Fields Young Bailey Dean Romero Bryant King Wells").split()
    users = excluded["users"]
    names = {(u["name"]["first_name"].casefold(), u["name"]["last_name"].casefold())
             for u in users.values()}
    pool = [(a, b) for a, b in product(first, last) if (a.casefold(), b.casefold()) not in names]
    if len(pool) < N:
        raise ValueError("insufficient new names")
    rng = Random(seed(sample_seed, "identity"))
    rng.shuffle(pool)
    emails = {u["email"].casefold() for u in users.values()}
    payments = {p for u in users.values() for p in u["payment_methods"]}
    payments.update(p["payment_method_id"] for o in excluded["orders"].values()
                    for p in o["payment_history"] if "payment_method_id" in p)
    codes = {u["address"]["zip"] for u in users.values()}
    uids, oids = set(users), set(excluded["orders"])

    def reserve(taken, make):
        for _ in range(10000):
            value = make()
            if value not in taken:
                taken.add(value)
                return value
        raise ValueError("no unused identity")

    for i, (given, family) in enumerate(pool[:N], start=offset):
        tag = f"{given.lower()}_{family.lower()}"
        uid = reserve(uids, lambda: f"{tag}_{rng.randrange(1000,10000)}")
        email = reserve(emails, lambda: f"{tag.replace('_','.')}{rng.randrange(1000,10000)}@example.com")
        oid = reserve(oids, lambda: f"#W{rng.randrange(1000000,10000000)}")
        source = rng.choice(("credit_card", "paypal", "gift_card"))
        pay = reserve(payments, lambda: f"{source}_{rng.randrange(1000000,10000000)}")
        method = dict(source=source, id=pay)
        if source == "credit_card":
            method.update(brand=rng.choice(("visa", "mastercard")), last_four=f"{rng.randrange(10000):04d}")
        elif source == "gift_card":
            method.update(balance=10000.0)
        zipcode = reserve(codes, lambda: f"{rng.randrange(75000,78000)}")
        address = dict(address1=f"{501+i} Sample Lane", address2=f"Unit {i+1}", city="Dallas",
                       country="USA", state="TX", zip=zipcode)
        yield uid, dict(name=dict(first_name=given, last_name=family), address=address,
                        email=email, orders=[oid], payment_methods={pay: method})


def _generate(source, excluded, used, *, sample_seed=PANEL_SEED, offset=OFFSET,
              kinds=choice_panel.GOODS, basket_fn=extra._basket):
    rows = _design(kinds=kinds, sample_seed=sample_seed)
    data = dict(source, users=dict(source["users"]), orders=dict(source["orders"]))
    identities = list(_identities(excluded, sample_seed=sample_seed, offset=offset))
    if len({group(u) for u, _ in identities} - {group(u) for u in excluded["users"]}) != N:
        raise ValueError("customer collision")
    # 跨角色去重。历史篮子、旧商品集合和新商品集合均不得成为新任务的任一集合。
    blocked = {extra._contents(o) for o in excluded["orders"].values()}
    blocked.update(values for _, values in used)
    catalog, pivots = extra._catalog(source["products"])
    allocated = []
    for index, ((uid, user), row) in enumerate(zip(identities, rows)):
        for attempt in range(4096):
            candidate = basket_fn(source["products"], catalog, pivots, uid, user, row,
                                  index, attempt, sample_seed=sample_seed, offset=offset)
            if candidate is None:
                continue
            order, option = candidate
            keys = {extra._contents(order)}
            keys.update(values for kw in option[:2] for _, values in fresh._targets(kw))
            if keys & blocked:
                continue
            if len({i["name"].casefold() for i in order["items"]}) != len(order["items"]):
                continue
            blocked.update(keys)
            break
        else:
            raise ValueError("insufficient unused baskets and targets")
        data["users"][uid] = user
        data["orders"][order["order_id"]] = order
        row["field"] = option[3]
        allocated.append((uid, row, option))
    if len(allocated) != N or any(len(data[k]) != len(source[k]) + N for k in ("users", "orders")):
        raise ValueError("panel size mismatch")
    return data, allocated


def _build(root, sample_seed, history, check_frozen, generate):
    source, _ = pre_panel._source(root)
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Task
    main = choice_panel.tasks(root) + choice_panel.initial(root)
    excluded, used, hashes = history(source, main, fresh._reference_sets(root, main))
    check_frozen(hashes)
    data, inventory = generate(source, excluded, used)
    tools = {t.get_info()["function"]["name"]: t for t in ALL_TOOLS}
    info, first, final, payload = [], [], [], []
    for uid, row, option in inventory:
        text = extra._instruction(data, uid, row, option, sample_seed=sample_seed)
        target, spare = option[:2]
        acts = choice_panel._verify(data, tools, row["kind"], target, spare)
        for dest, action in ((first, acts[int(row["revision"])]), (final, acts[0])):
            dest.append(Task(user_id=uid, instruction=text, actions=[deepcopy(action)], outputs=[]))
        info.append(row)
        payload.append([uid, text, acts[0].name, target, spare, row, []])

    def cell(row):
        return "/".join(str(int(row[k])) for k in FACTORS)

    report = dict(seed=sample_seed, n=N, sha256=extra._digest(payload),
                  database_sha256=extra._digest(data), **hashes,
                  overlap=0, synthetic=True, base_users=len(source["users"]),
                  base_orders=len(source["orders"]), added_users=N, added_orders=N,
                  strata=Counter(f"{a.name}/{len(a.kwargs.get('item_ids', []))}"
                                 for t in final for a in t.actions),
                  conditions=Counter(f"{r['kind']}/{r['size']}/{int(r['revision'])}/"
                                     f"{int(r['partial'])}/{int(r['tight'])}" for r in info),
                  budget_model=Counter(f"{int(r['tight'])}/{int(r['second'])}" for r in info),
                  cells=Counter(cell(r) for r in info),
                  kind_cells=Counter(r["kind"] + "/" + cell(r) for r in info),
                  **{k: sum(r[k] for r in info) for k in (*FACTORS, "alternative")})
    return first, final, info, report, data


@lru_cache(maxsize=2)
def _panel(root):
    return _build(root, PANEL_SEED, _history, _check_frozen, _generate)


def initial(root):
    return deepcopy(_panel(Path(root).resolve())[0])


def tasks(root):
    return deepcopy(_panel(Path(root).resolve())[1])


def labels(root):
    return deepcopy(_panel(Path(root).resolve())[2])


def summary(root):
    return deepcopy(_panel(Path(root).resolve())[3])


def database(root):
    return deepcopy(_panel(Path(root).resolve())[4])


def _rows(tasks_list, split):
    return [dict(domain="retail", split=split, index=i, id=f"retail/{split}/{i}",
                 group=group(t.user_id)) for i, t in enumerate(tasks_list)]


def rows(root):
    return _rows(tasks(root), SPLIT)


def _study(root, name, split, rows_fn):
    if name != split or Path(root).resolve() != ROOT.resolve():
        raise ValueError("unknown panel or source")
    smoke = choice_panel.study(root, "choice44")["smoke"]
    dev = rows_fn(root)
    if len({x["group"] for x in smoke + dev}) != N + 1:
        raise ValueError("smoke overlap")
    return dict(smoke=smoke, dev=dev)


def study(root, name):
    return _study(root, name, SPLIT, rows)


if __name__ == "__main__":
    print(json.dumps(summary(ROOT), sort_keys=True))
