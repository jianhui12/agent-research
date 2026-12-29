"""仅在商品定位未完成时分离身份前缀和交易正文。所有试签以原始历史为准。"""
import re

from .conflict_profile import matched
from .intent_scope import ticket
from .link_bundle import bundle, _turns, OP_ITEM, OP_EXCHANGE
from .open_intake import EMAIL
from .open_space import CHANGE, EXCHANGE, PM
from .op_policy import action, records
from .pre_joint import _joint


# 仅允许句首完整、带标签的身份子句。分隔符之后的正文始终保留。
PREFIX = re.compile(
    r"(?:(?P<greeting>hi(?: there)?|hello(?: there)?|hey|good (?:morning|afternoon|evening))"
    r"|(?:my )?(?:full )?name\s*(?:is |: ?)(?P<name>[a-z][a-z'-]* [a-z][a-z'-]*)"
    r"|(?:my )?e-?mail(?: address)?\s*(?:is |: ?)(?P<email>"+EMAIL.pattern+r")"
    r"|(?:my )?(?:zip(?: code)?|postal code)\s*(?:is |: ?)(?P<zip>\d{5}))"
    r"(?:\s*[,;.!]+\s*(?:and\s+)?|\s+and\s+|$)", re.I)
RESERVED = re.compile(
    r"\b(?:no|not|don't|never|only|if|unless|except|wait|stop|cancel|return|refund|"
    r"hold|pay|instead|avoid|change|exchange|withdraw|reject|refuse|without|pause)\b")
RESTRICTED = re.compile(r"\b(?:not|never|except|only|instead of|rather than|exclude|"
                        r"reject|refuse|avoid|neither|either|unless|ignore|skip|or)\b")


def _clean(text, profile, names):
    original = s = " ".join(text.lower().replace("’", "'").split())
    person = profile.get("name") or {}
    identity = {"name": " ".join(str(person.get(k, "")) for k in ("first_name", "last_name")).strip(),
                "email": profile.get("email"), "zip": (profile.get("address") or {}).get("zip")}
    while (m := PREFIX.match(s)):
        field, value = m.lastgroup, m[m.lastgroup]
        if field == "name" and (RESERVED.search(value) or PM.search(value) or value in names):
            return original
        known = identity.get(field)
        if known and str(known).lower() != value:
            return original
        s = s[m.end():]
    for name in names:
        # 完整品名后的请求引导可简化。没有匹配的限定语一律保留。
        pat = (r"(?<!\w)(?:for (?:the |my )?)?("+re.escape(name)+r"),\s*"
               r"i (?:want|need|would like|prefer) (?:a|the) (?:version|model|one) "
               r"(?:with|in) (?=\S)")
        s = re.sub(pat, r"\1 ", s)
    return s


def _named(view, items):
    """全名按最长优先，只使用客户提及的订单内唯一条目。"""
    table = {}
    for item in items:
        table.setdefault(item["name"].lower(), []).append(item)
    pattern = r"(?<!\w)(?:"+"|".join(map(re.escape, sorted(table, key=len, reverse=True)))+r")(?!\w)"
    chosen = []
    for _, text in _turns(view):
        for word in re.findall(pattern, text):
            if len(table[word]) != 1:
                return []
            x = table[word][0]
            if x not in chosen:
                chosen.append(x)
    return chosen


def _refine(h, prior, oid, space):
    fail = dict(space, blocked=True, choices=[], read=None)
    raw = bundle(h, prior, oid)
    if (not raw or raw.get("blocked") or raw["operation"] != space["operation"]
            or raw["oid"] != oid or raw["missing"] not in ("item", "variant")):
        return fail
    uid, profile, orders = matched(h)
    if not uid or not profile or oid not in profile["orders"]:
        return fail
    items = orders[oid]["items"]
    names = sorted({x["name"].lower() for x in items}, key=lambda x: (-len(x), x))
    if not names or not all(names):
        return fail
    view = [(r, _clean(v, profile, names) if r == "customer" else v) for r, v in h]
    if any(r == "customer" and PREFIX.match(s) for r, s in view):
        # 有未被消费的元数据前缀，可能与现有账户事实冲突。
        return fail
    texts = [s for _, s in _turns(view)]
    if any(RESTRICTED.search(t) for t in texts):
        return space
    gate = bundle(view, prior, oid)
    if (not gate or gate.get("blocked") or gate["operation"] != space["operation"]
            or gate["oid"] != oid or gate["missing"] in ("order", "operation", "other")):
        return fail
    named = _named(view, items)
    if not 1 <= len(named) <= 3:
        return space
    by_id = {x["item_id"] for x in named}
    pids = {x["product_id"] for x in named}
    if len(by_id) != len(named) or len(pids) != len(named):
        return space
    if prior and (prior["name"] != space["operation"] or prior["kwargs"]["order_id"] != oid
                  or set(prior["kwargs"]["item_ids"]) != by_id):
        return fail
    clean = _joint(view, prior, oid, gate)
    if clean.get("blocked"):
        return fail
    if clean["read"]:
        if clean["read"] not in [action("get_product_details", product_id=p) for p in pids]:
            return space
        return clean
    if clean["choices"]:
        for a in clean["choices"]:
            if (a["name"] != space["operation"] or a["kwargs"]["order_id"] != oid
                    or set(a["kwargs"]["item_ids"]) != by_id or not ticket(h, a)):
                return fail
        return clean
    # 绑定不完整时最多补一项只读查询。补读不增加商品、不产生草案。
    if clean["missing"] == "item" and any(OP_ITEM.search(t) or OP_EXCHANGE.search(t) for t in texts):
        known = list(records(h))
        for item in named:
            req = action("get_product_details", product_id=item["product_id"])
            if not any(a == req for a, _ in known):
                return dict(oid=oid, operation=space["operation"], read=req,
                            choices=[], focus=None, missing="variant")
    return clean


def refine(h, prior, oid, space):
    """只对 v41 未决商品问题补证。保留已有方案、读取和所有阻断。"""
    if (not oid or space.get("oid") != oid or space.get("blocked") or space.get("read")
            or space.get("choices") or space.get("operation") not in (CHANGE, EXCHANGE)
            or space.get("missing") not in ("item", "variant")):
        return space
    try:
        return _refine(h, prior, oid, space)
    except (TypeError, KeyError, ValueError, IndexError, AttributeError, StopIteration, ArithmeticError):
        return dict(space, choices=[], read=None, blocked=True)
