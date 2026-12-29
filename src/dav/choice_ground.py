"""以订单和各商品目录约束解析。客户话语的匹配副本不能用于授权或写入。"""
from itertools import product
from math import prod
import re

from .choice_space import LIMIT, PAYMENT_ID, RESTRICT, _domain, _questions
from .conflict_profile import matched
from .intent_scope import ticket
from .link_bundle import MANY, _turns, bundle
from .open_facets import _norm, _pat
from .open_space import CHANGE, EXCHANGE, _method_ids
from .op_policy import action, records
from .pre_clauses import _clean, PREFIX
from .pre_joint import _resolve


# 只匹配到标点或句尾为止的礼貌语。价格、时间、渠道等条件保留给原安全门。
COURTESY = re.compile(
    r"\b(?:if possible|(?:please )?(?:let me know )?if you need (?:any )?"
    r"(?:(?:more|additional|further) )?(?:info(?:rmation)?|details)(?: from me)?"
    r"(?:,? (?:please )?let me know)?)(?=\s*(?:[,.!?;]|$))")
CARD = re.compile(r"\b(?:micro[ -]?)?sd[ -]card\b")
UNITS = (
    (r"hours?|hrs?|h", "h"), (r"minutes?|mins?", "min"),
    (r"megapixels?|mp", "mp"), (r"megabytes?|mb", "mb"),
    (r"watts?", "w"), (r"volts?|v", "v"), (r"milliamp(?:ere)? hours?|mah", "mah"),
)


def _units(s):
    s = _norm(s)
    for unit, target in UNITS:
        s = re.sub(r"(?<=\d)\s*(?:"+unit+r")\b", target, s)
    return s


def _surface(s, profile, names, items):
    s = COURTESY.sub(" ", s.lower().replace("’", "'"))
    s = _clean(s, profile, names)
    if PREFIX.match(s):
        raise ValueError("unverified identity clause")
    # 必须由订单属性本身证明该标签确为二值字段。归属商品和在售值在后面再核。
    for item in items:
        for k, v in item["options"].items():
            if _norm(v) not in {"yes", "no", "true", "false"}:
                continue
            field = _norm(k)
            key = re.escape(field).replace(r"\ ", r"[ -]+")
            no = "no" if _norm(v) in ("yes", "no") else "false"
            s = re.sub(r"\bwithout (?:the )?"+key+r"(?=\s*(?:[,.;!?]|$|and\b))",
                       lambda _: field+" "+no, s)
    return s


def _project(item, cat, parts):
    # 单位只能改写为同量纲同数量单位的规范拼法，不换算、不取最近值。
    def normal(row):
        return dict(row, options={k:_units(v) for k,v in row["options"].items()})
    variants = {k:normal(v) for k,v in cat.items()}
    values = {_units(v) for variant in variants.values() for v in variant["options"].values()}
    # “SD card storage” 等后置字段简称，仅在它唯一指向该值所属的字段时补全。
    pairs = set()
    fields = {_norm(k) for k in item["options"]}
    for row in variants.values():
        for k, v in row["options"].items():
            label = _norm(k)
            short = label.split()[0]
            if (short != label and short not in values and
                    sum(f.split()[0] == short for f in fields) == 1):
                pairs.add((v, short, label))
    def canonical(piece):
        text = _units(PAYMENT_ID.sub(" ", piece))
        for v, short, label in sorted(pairs):
            text = re.sub(_pat(v+" "+short)+r"(?=\s*(?:[,.!?;]|$|and\b))",
                          lambda _: v+" "+label, text)
        return text
    return _domain(normal(item), variants, [canonical(piece) for piece in parts])


def _ground(h, prior, oid, space):
    uid, profile, orders = matched(h)
    if not uid or not profile or oid not in profile["orders"]:
        raise ValueError("unverified account")
    order = orders[oid]
    items = order["items"]
    names = sorted({x["name"].lower() for x in items}, key=lambda x: (-len(x), x))
    view = [(r, _surface(t, profile, names, items) if r == "customer" else t) for r,t in h]
    gate = bundle(view, prior, oid)
    if (not gate or gate.get("blocked") or gate["oid"] != oid or
            gate["operation"] not in (CHANGE, EXCHANGE) or
            space.get("operation") not in (None, gate["operation"]) or
            gate["missing"] not in ("item", "variant", "payment", None)):
        raise ValueError("scope")
    op = gate["operation"]
    turns = list(_turns(view))
    texts = [s for _, s in turns]
    if any(RESTRICT.search(t) for t in texts):
        raise ValueError("restricted")
    known = list(records(h))
    rows, read = _resolve(turns, items, known)
    selected = [x for x, _ in rows]
    ids = [x["item_id"] for x in selected]
    old = (prior or {}).get("kwargs", {})
    if (read or not 1 <= len(rows) <= 3 or len(set(ids)) != len(rows)
            or len({x["product_id"] for x in selected}) != len(rows)
            or len(rows) < 2 and any(MANY.search(t) for t in texts)
            or len(rows) < 3 and any(re.search(r"\bthree (?:items|products)\b", t) for t in texts)
            or prior and (prior["name"] != op or old["order_id"] != oid or old["item_ids"] != ids)):
        raise ValueError("ambiguous targets")
    out = dict(oid=oid, operation=op, missing="variant", choices=[], read=None, focus=None,
               suggestible=False, queries=[])
    cats, profiles, sets, goals = [], [], [], []
    for x, pieces in rows:
        req = action("get_product_details", product_id=x["product_id"])
        seen = [v for a, v in known if a == req]
        if not seen:
            return dict(out, read=req)
        cat = seen[-1]
        if cat["product_id"] != x["product_id"] or not cat["variants"]:
            raise ValueError("wrong catalog")
        cats.append(cat["variants"])
        mode, domain, goal = _project(x, cat["variants"], pieces)
        profiles.append(mode)
        sets.append(domain)
        goals.append(goal)
    paid = order["payment_history"]
    if len(paid) != 1 or paid[0]["transaction_type"] != "payment":
        raise ValueError("payment history")
    # 只从付款解析副本移除与商品目录完整匹配的存储介质。银行卡、礼品卡保持原样。
    media = {_norm(v) for cat in cats for row in cat.values() for v in row["options"].values()
             if CARD.fullmatch(_norm(v))}
    pay = [CARD.sub(lambda m:" " if _norm(m[0]) in media else m[0], t) for t in texts]
    methods = _method_ids(pay, profile["payment_methods"], paid[0]["payment_method_id"], op, old)
    if len(methods) != 1:
        return dict(out, missing="payment")
    width = prod(map(len, sets))
    plans = []
    if 0 < width <= LIMIT:
        for combo in product(*sets):
            a = action(op, order_id=oid, item_ids=ids, new_item_ids=list(combo),
                       payment_method_id=methods[0])
            if ticket(h, a):
                plans.append(a)
        if not plans:
            return dict(out, missing="payment")
    ready = len(plans) == 1 and all(goals) and all("unknown" not in p.values() for p in profiles)
    queries = [] if ready else _questions(selected, cats, profiles, plans, width == 0)
    return dict(out, choices=plans, profiles=profiles, width=width, queries=queries,
                suggestible=bool(plans) and all(goals), missing=None if ready else "variant",
                prompt=queries[-1]["prompt"] if queries else None)


def ground(h, prior, oid, space):
    """只对 v44 未决的换货、商品修改补充取证，批准边界保持不变。"""
    if (not oid or space.get("oid") not in (None, oid) or space.get("read")
            or space.get("operation") not in (None, CHANGE, EXCHANGE)
            or not space.get("blocked") and not space.get("missing") and len(space["choices"]) == 1):
        return space
    try:
        return _ground(h, prior, oid, space)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, StopIteration, ArithmeticError):
        return dict(space, blocked=True, choices=[], read=None, suggestible=False, queries=[])
