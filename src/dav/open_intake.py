"""只核实公开身份并读取所属订单，绝不签发或执行交易。"""
import re
from .op_policy import WRITES, account, action, lookup, records, say, words
from .suffix_binding import mentions


EMAIL = re.compile(r"(?<![\w.+-])[\w.%+-]+@[\w-]+(?:\.[\w-]+)+(?![\w-])", re.I)
NAME = r"([A-Za-z][A-Za-z'’-]*)"
FULL = re.compile(
    r"(?:\b(?:(?:my |the )?(?:full )?name is|i am|i'm|this is|name:)\s*|^)" + NAME +
    r"\s+" + NAME + r"(?=\s*(?:$|[,!.;]|\b(?:and|my|zip|postal|[0-9]{5}\b)))", re.I)
ZIP = re.compile(r"\b(?:zip(?:\s*code)?|postal code)\s*(?:is|:|=)?\s*([0-9]{5})\b", re.I)
EXCLUDE = set("i my me hi hello yes no sure okay return cancel want need looking order exchange "
              "like for the is am a change please name email zip code address thanks cannot".split())
ASK_LOGIN = "What is the email on your account, or your first name, last name and ZIP code?"
ASK_ORDER = "Which order number on your account should I check?"


def _login(h, seen):
    customers = [s.strip().replace("’", "'") for r,s in h if r=="customer"]
    if len({s.strip() for i,(r,s) in enumerate(h) if r=="tool" and i and
            h[i-1][0]=="agent" and h[i-1][1]["name"].startswith("find_user_id_")
            and re.fullmatch(r"[\w.-]+",s.strip())}) > 1:
        return say("I cannot verify a single account. I have not made any changes.")
    email = name = zipcode = None
    for s in customers:
        addresses = set(EMAIL.findall(s))
        if addresses:
            email = (next(iter(addresses)) if len(addresses)==1 and not
                     re.search(r"\b(?:not|wrong|old|don't use|instead of)\b",s,re.I) else None)
        clean = EMAIL.sub(" ",s).strip(" ,")
        first = re.search(r"\bfirst name\s*(?:is|:|=)?\s*"+NAME,clean,re.I)
        last = re.search(r"\blast name\s*(?:is|:|=)?\s*"+NAME,clean,re.I)
        pair = FULL.search(clean)
        full = (first[1],last[1]) if first and last else pair.groups() if pair else None
        codes = set(ZIP.findall(clean))
        if not codes and (full or re.fullmatch(r"[0-9]{5}[.!]?",clean)):
            codes = set(re.findall(r"(?<![\w#])([0-9]{5})(?![\w-])",clean))
        if full and not any(x.lower() in EXCLUDE for x in full) and not re.search(
                r"\b(?:wrong|instead of|not|old|recipient|ship to)\b",clean,re.I):
            if name and full != name:
                zipcode = None
            name = full
        if codes:
            zipcode = next(iter(codes)) if len(codes)==1 else None
    trials = []
    if email:
        trials.append(action("find_user_id_by_email",email=email))
    if name and zipcode:
        trials.append(action("find_user_id_by_name_zip",first_name=name[0],last_name=name[1],zip=zipcode))
    for a in trials:
        if a not in seen:
            return a
    if name and not zipcode:
        return say("What is the ZIP code on your account?")
    if zipcode and not name:
        return say("What are the first and last names on your account?")
    failed = {a["name"] for a in seen if a["name"].startswith("find_user_id_")}
    if failed=={"find_user_id_by_email"}:
        return say("I couldn't match that email. What are your first name, last name and ZIP code?")
    if failed=={"find_user_id_by_name_zip"}:
        return say("I couldn't match those details. What is the email address on your account?")
    if failed:
        return say("I couldn't verify the account. Please check and correct the details you gave me.")
    return say(ASK_LOGIN)


def _claimed(h):
    for role,s in reversed(h):
        if role=="customer":
            ids = {"#"+n.upper() for n in re.findall(r"\b(w\d+)\b",s,re.I)}
            if ids:
                return ids
    return set()


def _status(text):
    delivered = re.search(r"\b(?:return\w*|exchange\w*|refund|swap|replace\w*)\b",text)
    pending = re.search(r"\b(?:cancel\w*|modify|change|update)\b",text)
    if delivered and not pending:
        return "delivered"
    if pending and not delivered:
        return "pending"


def target(h):
    """只给出已读取的订单号。无编号时不以部分查询冒充唯一命中。"""
    uid, _, rows = lookup(h)
    ids = account(h).get("orders",[])
    if not uid or not isinstance(ids,list) or not ids or not all(isinstance(x,str) for x in ids):
        return
    allowed = set(ids)
    claimed = _claimed(h)
    if claimed:
        if len(claimed)==1 and claimed <= allowed and claimed <= set(rows):
            return next(iter(claimed))
        return
    if not allowed <= set(rows):
        return
    if len(allowed)==1:
        return next(iter(allowed))
    text = words(h)
    status = _status(text)
    eligible = {k for k in allowed if status is None or rows[k].get("status")==status}
    named = {k for k in allowed if any(mentions(text,item.get("name","")) or
             mentions(text,item.get("item_id","")) for item in rows[k].get("items",[]))}
    if named:
        eligible &= named
    if len(eligible)==1:
        return next(iter(eligible))


def intake(h):
    """返回下一次只读补查、必要问题，或交回主控制器。"""
    if not h or any(r=="customer" and "###STOP###" in s for r,s in h):
        return
    seen = [a for a,_ in records(h)]
    if any(a["name"] in WRITES for a in seen):
        return
    uid, _, rows = lookup(h)
    if not uid:
        return _login(h,seen)
    read = action("get_user_details",user_id=uid)
    if read not in seen:
        return read
    ids = account(h).get("orders",[])
    if not isinstance(ids,list) or not ids or not all(isinstance(x,str) for x in ids):
        return say("I couldn't verify an order on this account. I haven't made any changes.")
    if target(h):
        return
    claimed = _claimed(h)
    if claimed:
        if len(claimed)!=1 or not claimed <= set(ids):
            return say(ASK_ORDER)
        a = action("get_order_details",order_id=next(iter(claimed)))
        return say(ASK_ORDER) if a in seen else a
    text = words(h)
    if not re.search(r"\b(?:cancel\w*|order\w*|return\w*|exchange\w*|refund|swap|replace\w*|"
                     r"modify|change|update|package)\b",text):
        return
    # 不按列表顺序选中目标。证据不足时请客户指明订单。
    if len(ids)<=3:
        for oid in ids:
            a = action("get_order_details",order_id=oid)
            if oid not in rows and a not in seen:
                return a
    return say(ASK_ORDER)
