"""逐件条件的可行域和询问分区。只生成待披露的交易，不产生批准。"""
from collections import defaultdict
from itertools import product
from math import prod
import re

from .conflict_profile import matched
from .intent_scope import ticket
from .link_bundle import MANY, bundle, _turns
from .link_semantic import boolean_text
from .open_facets import _norm, _pat, SIZES, FUNCTION
from .open_joint import ASK
from .open_space import CHANGE, EXCHANGE, _method_ids
from .op_policy import action, records
from .pre_clauses import _clean, PREFIX
from .pre_joint import _resolve


LIMIT = 64
RESTRICT = re.compile(
    r"\b(?:not|never|only|instead of|rather than|or|reject|refuse|avoid|exclude|ignore|skip|"
    r"add|remove|more than|less than|before|later|none|neither|except|all items|entire order)\b")
FILL = (FUNCTION - {"little", "big", "small", "loose", "tight", "bigger", "smaller", "larger",
                    "too", "different", "wrong", "same", "keep", "yes"}) | set(
    "require needs expect desired following requirements details specification replacements"
    " versions models choose here listed preferences per changes requests must respectively"
    " pending delivered requested particular including additional form cover already"
    " transaction via".split())
PAYMENT_ID = re.compile(r"\b(?:gift_card|credit_card|paypal)_\w+\b")
REST = re.compile(
    r"\b(?:(?:keep|leave|retain) )?(?:(?:all )?(?:the )?other (?:details|spec(?:ification)?s|"
    r"options|attributes|features)|everything else|the rest) "
    r"(?:(?:is|should|must|be|stay|stays|remain|remains|the) )*(?:same|unchanged)\b")


def _vocabulary(item, variants):
    """解析全集含停售规格。停售或价差不能用来推断同义词的归属。"""
    base = {k: _norm(v) for k, v in item["options"].items()}
    keys = {_norm(k): k for k in base}
    if (not base or not all(keys) or len(keys) != len(base) or not all(base.values())
            or any(v is None for v in item["options"].values())):
        raise ValueError("invalid keys")
    values = defaultdict(set)
    rows = {}
    for sku, row in variants.items():
        opts = {k: _norm(v) for k, v in row["options"].items()}
        if (opts.keys() != base.keys() or not all(opts.values()) or
                any(v is None for v in row["options"].values())):
            raise ValueError("inconsistent catalog")
        rows[sku] = opts
    for opts in [base, *rows.values()]:
        for k, value in opts.items():
            values[value].add((k, value))
    for short, long in SIZES.items():
        if short not in values and long in values:
            for k, value in values[long]:
                if "size" in _norm(k):
                    values[short].add((k, value))
    return base, rows, keys, values


def _update(text, base, keys, values, memory):
    """保留多轮中最后一次明确指示。同轮同字段有冲突时等待完整重述。"""
    rest = bool(REST.search(text))
    text = REST.sub(" ", text)
    terms = sorted(keys.keys() | values.keys(), key=lambda s: (-len(s), s))
    token = re.compile("|".join(map(_pat, terms)))
    marks = list(text)
    changes = defaultdict(set)
    named = set()
    pending = None
    end = 0
    for m in token.finditer(text):
        w = m[0]
        left, right = text[:m.start()], text[m.end():]
        if not re.fullmatch(r"(?:\s|[:=]|to\b|in\b|of\b|is\b|a\b|should\b|be\b)*", text[end:m.start()]):
            pending = None
        if w in keys and not (pending is not None and w in values):
            k = keys[w]
            named.add(k)
            if (re.search(r"\bany\s+$", left) or re.match(r"\s*[:=]?\s*any\b", right)):
                changes[k].add(("free", None))
            elif (re.search(r"\b(?:keep|leave|same|original|retain|keeping)\s+(?:the |my )?$", left)
                  or re.match(r"\s+(?:(?:stay|stays|remain|remains|is|the)\s+)*(?:same|unchanged)\b", right)):
                changes[k].add(("keep", base[k]))
            pending = k
        else:
            pairs = {(k, v) for k, v in values[w] if pending is None or k == pending}
            if (len(pairs) != 1 or (w in ("yes", "no", "true", "false") and pending is None)):
                return False
            k, v = next(iter(pairs))
            changes[k].add(("fixed", v))
            pending = None
        end = m.end()
        marks[m.start():end] = " "*(end - m.start())
    residue = set(re.findall(r"\b\w+\b", "".join(marks))) - FILL
    if any(("keep", base[k]) in row for k, row in changes.items()):
        residue -= {"keep", "same", "retain"}
    if residue or any(len({v for _, v in row}) > 1 for row in changes.values()):
        return False
    for k in named - changes.keys():
        memory.pop(k, None)
    for k, row in changes.items():
        memory[k] = max(row)  # 同值时 keep 优先于 fixed。
    if rest:
        for k in base:
            memory.setdefault(k, ("keep", base[k]))
    return True


def _domain(item, variants, pieces):
    base, rows, keys, values = _vocabulary(item, variants)
    memory = {}
    ambiguous = False
    for piece in pieces:
        text = _norm(PAYMENT_ID.sub(" ", piece))
        text = boolean_text(text, variants)
        if not _update(text, base, keys, values, memory):
            # 不能直接忽略目录外的词。只有逐字段完整重述才消除未决。
            memory.clear()
            ambiguous = True
        elif len(memory) == len(base):
            ambiguous = False
    modes = {k: memory.get(k, ("unknown", None))[0] for k in base}
    if ambiguous:
        return modes, [], False
    ids = sorted(s for s, opts in rows.items()
                 if s != item["item_id"] and opts != base and variants[s].get("available") is True
                 and all(v is None or opts[k] == v for k, (_, v) in memory.items()))
    if len({tuple(sorted(rows[s].items())) for s in ids}) != len(ids):
        return modes, [], False
    target = any(v is None or base[k] != v for k, (_, v) in memory.items())
    return modes, ids, target


def _partition(values):
    labels = {}
    return [labels.setdefault(v, len(labels)) for v in values]


def _questions(items, catalogs, profiles, plans, reset):
    """按交易而非单商品计数。付款和库存会改变同一答案覆盖的整单集合。"""
    slots = []
    answers = []
    for i, (item, cat, profile) in enumerate(zip(items, catalogs, profiles)):
        gaps = [k for k, mode in profile.items() if mode == "unknown"]
        if not gaps:
            gaps = [k for k, mode in profile.items() if mode == "free"]
        if reset:
            gaps = list(profile)
        if not gaps:
            continue
        slots.append(item["name"]+" ("+", ".join(gaps)+")")
        for k in gaps:
            vals = [str(cat[a["kwargs"]["new_item_ids"][i]]["options"][k]) for a in plans]
            labels = sorted(set(vals))
            sample = (" Listed options include "+", ".join(labels)+"."
                      if 1 < len(labels) <= 5 else "")
            ask = ASK+item["name"]+", what "+k+" should the replacement have?"+sample
            ask += " Please include any other requirements for this item."
            answers.append(dict(kind="field", fields=1, prompt=ask, groups=_partition(vals)))
    if not answers:
        raise ValueError("missing question")
    prompt = ("Which exact specifications should each replacement have? Please name each item "
              "with the desired values for "+", ".join(slots)+
              ". Include the features you want kept the same.")
    answers.append(dict(kind="joint", fields=len(answers), prompt=prompt,
                        groups=_partition(zip(*(q["groups"] for q in answers)))))
    return answers


def _expand(h, prior, oid, space):
    op = space["operation"]
    raw = bundle(h, prior, oid)
    bad = dict(space, blocked=True, read=None, choices=[])
    if (not raw or raw.get("blocked") or raw["operation"] != op or raw.get("oid") != oid
            or raw.get("missing") not in ("item", "variant")):
        return bad
    uid, profile, orders = matched(h)
    if not uid or not profile or oid not in profile["orders"]:
        return bad
    order = orders[oid]
    items = order["items"]
    names = sorted({x["name"].lower() for x in items}, key=lambda x: (-len(x), x))
    view = [(r, _clean(t, profile, names) if r == "customer" else t) for r, t in h]
    turns = list(_turns(view))
    texts = [s for _, s in turns]
    if any(RESTRICT.search(s) or PREFIX.match(s) for s in texts):
        return dict(space, choices=[])
    known = list(records(h))
    try:
        rows, read = _resolve(turns, items, known)
    except ValueError:
        return space
    if read or not 1 <= len(rows) <= 3:
        return space
    selected = [x for x, _ in rows]
    ids = [x["item_id"] for x in selected]
    if (len(set(ids)) != len(rows) or len({x["product_id"] for x in selected}) != len(rows) or
            (len(rows) < 2 and any(MANY.search(t) for t in texts)) or
            (len(rows) < 3 and any(re.search(r"\bthree (?:items|products)\b", t) for t in texts))):
        return space
    old = (prior or {}).get("kwargs", {})
    if prior and (prior["name"] != op or old["order_id"] != oid or old["item_ids"] != ids):
        return bad
    catalogs, profiles, alternatives, goals = [], [], [], []
    for item, pieces in rows:
        req = action("get_product_details", product_id=item["product_id"])
        seen = [v for a, v in known if a == req]
        if not seen:
            return dict(space, read=req, choices=[])
        cat = seen[-1]
        if cat["product_id"] != item["product_id"] or not cat["variants"]:
            return bad
        catalogs.append(cat["variants"])
        modes, domain, target = _domain(item, cat["variants"], pieces)
        profiles.append(modes)
        alternatives.append(domain)
        goals.append(target)
    paid = order["payment_history"]
    if len(paid) != 1 or paid[0]["transaction_type"] != "payment":
        return bad
    methods = _method_ids(texts, profile["payment_methods"], paid[0]["payment_method_id"], op, old)
    if len(methods) != 1:
        return dict(space, missing="payment", choices=[], prompt=None, focus=None)
    width = prod(map(len, alternatives))
    plans = []
    if 0 < width <= LIMIT:
        for combo in product(*alternatives):
            a = action(op, order_id=oid, item_ids=ids, new_item_ids=list(combo),
                       payment_method_id=methods[0])
            if ticket(h, a):
                plans.append(a)
        if not plans:
            return dict(space, missing="payment", choices=[], prompt=None, focus=None)
    ready = len(plans) == 1 and all(goals) and all("unknown" not in p.values() for p in profiles)
    queries = [] if ready else _questions(selected, catalogs, profiles, plans, width == 0)
    return dict(oid=oid, operation=op, read=None, choices=plans, profiles=profiles,
                suggestible=bool(plans) and all(goals), queries=queries, width=width,
                missing=None if ready else "variant", focus=None,
                prompt=queries[-1]["prompt"] if queries else None)


def expand(h, prior, oid, space):
    """仅扩展 v43 安全门内未决商品；按同一未改写前缀逐笔试签。"""
    if (not oid or space.get("oid") != oid or space.get("blocked") or space.get("read")
            or space.get("operation") not in (CHANGE, EXCHANGE)
            or space.get("missing") not in ("item", "variant")):
        return space
    try:
        return _expand(h, prior, oid, space)
    except (KeyError, ValueError, TypeError, AttributeError, IndexError, StopIteration, ArithmeticError):
        return dict(space, blocked=True, read=None, choices=[])
