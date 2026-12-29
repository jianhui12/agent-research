"""只在已认证账户内查订单。定位结果不是提交许可，不改写客户历史。"""
import re

from .intent_guard import withdrawal
from .open_intake import ASK_ORDER, EMAIL, intake
from .op_policy import WRITES, account, action, identity, lookup, records, say


LIMIT = 6
ASK_ITEMS = "Which item or items are on that order? You can give the product names or item IDs."
ASK_STATE = "Has that order been delivered, or is it still pending?"
ASK_MORE = "What other item on the same order would help distinguish it from the others?"
ASK_ONE = "Which single order should I work on first? Please identify it by one order number."
ASK_INTENT = "What would you like to do with this order?"
ID = re.compile(r"\b(w\d+)\b",re.I)
UNKNOWN = re.compile(r"\b(?:unsure|forgot\w*|can't|cannot|don't|do not|not sure|no idea|"
                     r"not know|not remember|not have|no order number|lost|can't recall)\b")
DELIVERED = re.compile(r"\b(?:return(?:ing|s)?|exchang(?:es?|ing)|swaps?|replace(?:ments?)?|trading in)\b")
CANCEL = re.compile(r"\bcancel(?:lations?|ing|ling|s)?\b")
CHANGE = re.compile(r"\b(?:chang(?:es?|ing)|modify|modifications?|edits?|updates?|switch)\b")
PENDING = re.compile(r"\b(?:pending|not (?:yet )?(?:delivered|received|arrived|shipped)|"
                     r"(?:hasn't|haven't|wasn't) (?:been )?(?:delivered|received|arrived|shipped))\b")


def _status(turns):
    """交易动词优先于泛称改动。明确状态与交易要求矛盾时不给出目标。"""
    requested = stated = None
    for text in turns:
        delivered, cancel = bool(DELIVERED.search(text)), bool(CANCEL.search(text))
        if cancel or delivered:
            requested = "conflict" if delivered and cancel else ("pending" if cancel else "delivered")
        elif not requested:
            if CHANGE.search(text):
                requested = "pending"
            elif re.search(r"\brefund\b",text):
                requested = "delivered"
        pending = bool(PENDING.search(text))
        received = bool(re.search(r"\b(?:delivered|received|arrived)\b",PENDING.sub(" ",text)))
        if pending or received:
            stated = "conflict" if pending and received else ("pending" if pending else "delivered")
    if requested and stated and requested!=stated:
        return "conflict"
    return stated or requested


def _matches(turns, rows, candidates):
    """先对所有订单识别客户提到的商品，再取交集。最长名称避免短名误匹配。"""
    names, codes = {}, {}
    for oid,o in rows.items():
        for x in o["items"]:
            name = " ".join(x["name"].lower().split())
            code = x["item_id"]
            if not name or not isinstance(code,str) or not code:
                return set()
            names.setdefault(name,set()).add(oid)
            codes.setdefault(code.lower(),set()).add(oid)
    terms = sorted(set(names)|set(codes),key=lambda s:(-len(s),s))
    if not terms:
        return set()
    pattern = re.compile(r"(?<!\w)(?:"+"|".join(re.escape(s) for s in terms)+r")(?!\w)")
    for t in turns:
        t = ID.sub(" ",t)
        t = re.sub(r"\b(?:zip(?: code)?|postal code|ending in|last four)\s*(?:is|:)?\s*\d+\b"," ",t)
        for code in re.findall(r"\bitem\s+(?:id|number)\s*[:#]?\s*(\d+)\b",t):
            candidates &= codes.get(code,set())
        for match in pattern.finditer(t):
            v = match[0]
            if re.search(r"\b(?:not|except|without|instead of)\s+(?:the )?$",t[:match.start()]):
                return set()
            candidates &= names.get(v,set()) | codes.get(v,set())
    return candidates


def _locate(h):
    if not h or any(r=="customer" and "###STOP###" in x for r,x in h):
        return None,None
    if h[-1][0]=="customer" and withdrawal(h[-1][1]):
        return None,None
    sent = [a for r,a in h if r=="agent"]
    if any(a["name"] in WRITES for a in sent):
        return None,None

    def question(*texts):
        for text in texts:
            if say(text) not in sent:
                return say(text),None
        return None,None

    uid,_,rows = lookup(h)
    if not uid:
        if any(a["name"] in ("get_user_details","get_order_details") for a in sent):
            return None,None
        q = intake(h)
        return (q,None) if q and q not in sent else (None,None)
    profile = action("get_user_details",user_id=uid)
    requests = [i for i,(r,a) in enumerate(h) if r=="agent" and a["name"]=="get_user_details"]
    if not requests:
        return (None,None) if rows else (profile,None)
    if any(h[i][1]!=profile or identity(h[:i])!=uid for i in requests):
        return None,None
    allowed = account(h).get("orders")
    if (not isinstance(allowed,list) or not allowed or
            not all(isinstance(x,str) and re.fullmatch(r"#W\d+",x) for x in allowed)
            or len(set(allowed))!=len(allowed)):
        return None,None
    permitted = set(allowed)
    # 每条回执独立检查；lookup 会忽略不属于当前账号的返回值，不能把它当作未查。
    queried = set()
    for i,(r,a) in enumerate(h):
        if r!="agent" or a["name"] not in ("get_user_details","get_order_details"):
            continue
        if i+1>=len(h) or h[i+1][0]!="tool":
            return None,None
        _,row = next(records(h[i:i+2]))
        if a["name"]=="get_user_details":
            if not isinstance(row,dict) or row.get("user_id",uid)!=uid or row.get("orders")!=allowed:
                return None,None
            continue
        oid = a["kwargs"]["order_id"]
        if oid not in permitted or i<requests[0] or identity(h[:i])!=uid:
            return None,None
        queried.add(oid)
        if isinstance(row,dict) and (row.get("user_id")!=uid or row.get("order_id")!=oid):
            return None,None
    if not set(rows)<=permitted:
        return None,None

    turns, claimed, unknown, negated = [],set(),False,False
    for i,(role,s) in enumerate(h):
        if role!="customer":
            continue
        t = " ".join(EMAIL.sub(" ",s).lower().replace("’","'").split())
        turns.append(t)
        ids = {"#"+x.upper() for x in ID.findall(t)}
        if ids:
            negated = bool(re.search(r"\b(?:not|except|instead of)\s+(?:order\s+)?#?w\d+",t))
            claimed,unknown = ids,False
        elif UNKNOWN.search(t) and ("order" in t or "number" in t or
                                    (i and h[i-1][1] in (say(ASK_ORDER),say(ASK_ONE)))):
            unknown = True
    if negated or not claimed<=permitted:
        return question(ASK_ONE) if not unknown else (None,None)
    explicit = len(claimed)==1
    status = _status(turns)
    if status=="conflict":
        return question(ASK_INTENT,ASK_STATE)
    if not explicit and len(allowed)>LIMIT:
        return (None,None) if unknown else question(ASK_ORDER)
    if (not explicit and not status and say(ASK_ITEMS) not in sent and
            not re.search(r"\b(?:orders?|items?|package|purchase)\b"," ".join(turns))):
        return question(ASK_INTENT,ASK_ITEMS)
    required = sorted(claimed) if explicit else allowed
    for oid in required:
        if oid not in rows and oid not in queried and len(queried)<LIMIT:
            return action("get_order_details",order_id=oid),None
    if not set(required)<=set(rows):
        return (None,None) if unknown else question(ASK_ONE)
    candidates = claimed.copy() if claimed else permitted.copy()
    if status:
        candidates = {k for k in candidates if rows[k]["status"]==status}
    candidates = _matches(turns,rows,candidates)
    if len(candidates)==1:
        return None,next(iter(candidates))
    if explicit:
        return question(ASK_INTENT) if unknown else question(ASK_INTENT,ASK_ONE)
    questions = [] if status else [ASK_STATE]
    questions.append(ASK_ITEMS)
    if len(candidates)>1:
        questions.append(ASK_MORE)
    if not unknown and say(ASK_ORDER) not in sent:
        questions.append(ASK_ONE if claimed else ASK_ORDER)
    return question(*questions)


def locate(h):
    """返回下一步查证动作或唯一已读的所属订单。双空表示不能安全继续。"""
    try:
        return _locate(h)
    except (TypeError,AttributeError,KeyError,IndexError,ValueError,StopIteration):
        return None,None
