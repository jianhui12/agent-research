"""确认前联合判断商品归属、可售规格和整笔净额。只输出计划、补读或追问。"""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod
import re

from .conflict_profile import matched
from .intent_scope import ticket, amount
from .link_bundle import MANY, bundle, _preferences, _turns
from .link_semantic import _dictionary, _parts, bind_parts, boolean_text, FILL
from .open_facets import solve, _norm
from .open_joint import ASK
from .open_space import CHANGE, EXCHANGE, _method_ids
from .op_policy import action, records


def _clauses(turns, items):
    """只分解有逐件名称和独立目标的并列句，保留原有的序数和分别对应解析。"""
    refs = _dictionary(items)
    for q, s in _preferences(turns, items):
        hits = _parts(s, refs, [])
        if len(hits) != 2 or hits[0][2] == hits[1][2] or re.search(
                r"\b(?:respectively|instead of|rather than|not|only|or)\b", s):
            yield q, s
            continue
        (a, b, _), (c, d, _) = hits
        join, tail = s[b:c], s[d:]
        # 两件共享明确指定的目标，不把相邻的第二件偏好自动广播给第一件。
        shared = re.fullmatch(
            r"\s*[,.;]?\s*(?:should |must )?both (?:be |to |in |have |set to )(.+)", tail)
        if (shared and FILL.fullmatch(s[:a]) and
                re.fullmatch(r"\s+and\s+(?:the |my )?", join)):
            for name in (s[a:b], s[c:d]):
                yield q, name+" "+shared[1]
            continue
        # “blue for X and green for Y” 与 “X in blue and green for Y”。
        # 仅在第二项有明确 for 指向且切点唯一时移动边界。
        cuts = list(re.finditer(r"\s+and\s+|,\s*(?:and\s+)?", join))
        if (len(cuts) == 1 and re.search(r"\bfor (?:the |my )?$", join)
                and not tail.strip(" ,.!")):
            cut, = cuts
            yield q, s[:b+cut.start()]
            yield q, s[b+cut.end():]
            continue
        yield q, s


def _pair(rows, catalogs, values):
    """仅依据词义建立双射，缺货、价格和当前规格均不用于消除语义歧义。"""
    supports = []
    for (item, _), cat in zip(rows, catalogs):
        terms = set()
        for options in [item["options"], *(v["options"] for v in cat.values())]:
            for k, v in options.items():
                terms.add(_norm(k)+" "+_norm(v))
                if _norm(v) not in {"yes", "no", "true", "false"}:
                    terms.add(_norm(v))
        supports.append(terms)
    matches = [(a, b) for a, b in (values, values[::-1])
               if _norm(a) in supports[0] and _norm(b) in supports[1]]
    if len(matches) != 1:
        raise ValueError("ambiguous assignment")
    return matches[0]


def _resolve(turns, items, known):
    resolved = []
    for q, s in _clauses(turns, items):
        pair = re.fullmatch(r"(?:make )?(?:the )?one (?:in |to |with |should be )?(.+?)"
                            r"(?:,? and |, )(?:the )?other (?:one )?"
                            r"(?:in |to |with |should be )?(.+)", s)
        if not pair:
            resolved.append((q, s))
            continue
        rows = bind_parts(resolved, items)
        if len(rows) != 2 or rows[0][0]["product_id"] == rows[1][0]["product_id"]:
            raise ValueError("unscoped pair")
        cats = []
        for x, _ in rows:
            req = action("get_product_details", product_id=x["product_id"])
            seen = [v for a, v in known if a == req]
            if not seen:
                return [], req
            if seen[-1]["product_id"] != x["product_id"]:
                raise ValueError("mismatched catalog")
            cats.append(seen[-1]["variants"])
        a, b = _pair(rows, cats, pair.groups())
        resolved.extend([(q, "first "+a), (q, "second "+b)])
    return bind_parts(resolved, items), None


def _item_prompt(space, items):
    names = [x["name"]+" ("+x["item_id"]+")" for x in items]
    if not 1 <= len(names) <= 6:
        return space
    return dict(space, prompt="This order includes "+", ".join(names)+
                ". Which items should change, and what new specifications do you want for each?"
                " Please name each item with its changes.")


def _question(out, rows, catalogs, sets):
    """选最大分支占比最小的字段。无精确匹配时仅展示实际可售值，要求重述目标。"""
    ranks = []
    for i, (item, _) in enumerate(rows):
        z = sets[i]
        if len(z["ids"]) == 1:
            continue
        cat = catalogs[i]
        options = [cat[k]["options"] for k in z["ids"]] if z["ids"] else [
            v["options"] for k, v in cat.items() if k != item["item_id"]
            and v.get("available") is True and v["options"] != item["options"]]
        if not options:
            return dict(out, blocked=True, missing="variant", choices=[])
        fields = z["missing"] or sorted(item["options"])
        for field in fields:
            counts = Counter(str(row[field]) for row in options)
            ranks.append((bool(z["ids"]), Fraction(max(counts.values()), len(options)),
                          len(counts), i, field, sorted(counts)))
    _, _, _, i, field, values = min(ranks)
    item = rows[i][0]
    labels = [field]+[k for k in sets[i]["missing"] if k != field]
    sample = ", ".join(values[:5])
    lead = "Some listed "+field+" values are "+sample+". "
    if len(values) == 1:
        lead = "The listed alternative has "+field+" "+sample+". "
    prompt = (ASK+item["name"]+", what exact specifications should the replacement have? "+
              lead+"Please specify "+", ".join(labels)+" and any other changes.")
    return dict(out, missing="variant", focus=(item["name"], labels), prompt=prompt)


def _joint(h, prior, oid, space):
    uid, profile, orders = matched(h)
    op = space["operation"]
    expected = "delivered" if op == EXCHANGE else "pending"
    if (not uid or not profile or oid not in profile["orders"] or
            orders[oid]["status"] != expected):
        return dict(space, blocked=True, choices=[], read=None)
    order = orders[oid]
    items = order["items"]
    turns = list(_turns(h))
    texts = [s for q, s in turns]
    old = (prior or {}).get("kwargs", {})
    out = dict(oid=oid, operation=op, choices=[], read=None, focus=None, missing="item")
    known = list(records(h))
    try:
        rows, req = _resolve(turns, items, known)
        if req:
            return dict(out, read=req, missing="variant")
    except ValueError:
        return _item_prompt(out, items)
    ids = [x["item_id"] for x, _ in rows]
    if (not 1 <= len(rows) <= 3 or len(set(ids)) != len(rows)
            or len({x["product_id"] for x, _ in rows}) != len(rows)
            or (len(rows) < 2 and any(MANY.search(s) for s in texts))
            or (len(rows) < 3 and any(re.search(r"\bthree (?:items|products)\b", s) for s in texts))):
        return _item_prompt(out, items)
    if prior and (prior["name"] != op or old.get("order_id") != oid or old.get("item_ids") != ids):
        return dict(out, blocked=True)
    catalogs, sets = [], []
    for x, pieces in rows:
        req = action("get_product_details", product_id=x["product_id"])
        seen = [v for a, v in known if a == req]
        if not seen:
            return dict(out, read=req, missing="variant")
        cat = seen[-1]
        if cat["product_id"] != x["product_id"] or not cat["variants"]:
            return dict(out, blocked=True)
        variants = cat["variants"]
        z = solve(x, variants, [boolean_text(s, variants) for s in pieces])
        if z["blocked"]:
            return dict(out, blocked=True)
        catalogs.append(variants)
        sets.append(z)
    # solve 仅在客户明确开放某个属性时才会返回多个规格。缺偏好不以价格代填。
    count = prod(len(z["ids"]) for z in sets)
    if not count or count > 64:
        return _question(out, rows, catalogs, sets)
    paid = order["payment_history"]
    if len(paid) != 1 or paid[0]["transaction_type"] != "payment":
        return dict(out, blocked=True, missing="payment")
    methods = _method_ids(texts, profile["payment_methods"], paid[0]["payment_method_id"], op, old)
    if len(methods) != 1:
        return dict(out, missing="payment")
    plans = []
    for combo in product(*(z["ids"] for z in sets)):
        a = action(op, order_id=oid, item_ids=ids, new_item_ids=list(combo),
                   payment_method_id=methods[0])
        if ticket(h, a):
            delta = sum(amount(cat[k]["price"]) - amount(x["price"])
                        for cat, k, (x, _) in zip(catalogs, combo, rows))
            plans.append((delta, a))
    if not plans:
        return dict(out, missing="payment")
    best = min(d for d, _ in plans)
    out["choices"] = [a for d, a in plans if d == best]
    if len(out["choices"]) == 1:
        return dict(out, missing=None)
    tied = [dict(z, ids=sorted({a["kwargs"]["new_item_ids"][i] for a in out["choices"]}))
            for i, z in enumerate(sets)]
    if len(out["choices"]) > 6:
        out["choices"] = []
    return _question(out, rows, catalogs, tied)


def improve(h, prior, oid, space):
    """仅扩展 Follow.plan 已通过安全门但缺商品或规格的结果。没有执行和批准入口。"""
    if (space.get("blocked") or space.get("read") or space.get("oid") != oid or not oid
            or space.get("operation") not in (CHANGE, EXCHANGE)
            or space.get("missing") not in ("item", "variant")):
        return space
    try:
        # 拒绝过期的计划上下文和由更宽泛的后备入口推断的商品操作。
        if bundle(h, prior, oid) != space:
            return dict(space, blocked=True, read=None, choices=[])
        return _joint(h, prior, oid, space)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, StopIteration, ArithmeticError):
        return dict(space, blocked=True, read=None, choices=[])
