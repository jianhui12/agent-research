"""用公开证据解析换货指代和布尔属性。只返回待披露草案，不持有许可。"""
from collections import defaultdict
from itertools import product
from math import prod
import re

from .conflict_preference import norm
from .conflict_profile import matched
from .intent_scope import ticket
from .open_facets import solve, STOP
from .open_intake import target
from .open_joint import ASK, MIXED, relevant
from .open_space import EXCHANGE, _method_ids, _operation
from .op_policy import action, records, WRITES


ORD = {"first":0, "former":0, "second":1, "latter":1}
PAY_ONLY = re.compile(
    r"(?:(?:yes but|no|actually)[, ]+)?(?:please )?(?:use |pay with )?(?:my )?"
    r"(?:original (?:payment method|card)|paypal|gift card|credit card|"
    r"gift_card_\w+|credit_card_\w+|paypal_\w+)(?: instead)?[. !]*")
FILL = re.compile(
    r"(?:(?:hi|there|hello|please|i|i'd|would|like|to|exchange|an?|my|some|the|"
    r"of|both|pair|couple|and|items?|need|want|replace|swap|actually|make|change|"
    r"for|these|two|can|you|help|me|with|we|could)\b|[\s!.,:])*")


def _phrase(s):
    return r"(?<!\w)"+re.escape(s).replace(r"\ ",r"[- ]+")+r"(?!\w)"


def _dictionary(items):
    """只收录订单内名称、条目号和唯一可判定的末词。"""
    refs = defaultdict(set)
    options = {norm(v) for x in items for v in (*x["options"], *x["options"].values())}
    for j,x in enumerate(items):
        name = norm(x["name"])
        refs[name].add(j)
        refs[norm(x["item_id"])].add(j)
        last = name.split()[-1]
        if (last not in options and len(last)>=3 and last.isalpha() and
                last not in {"set","kit","one","case","item","product","card","order"}):
            refs[last].add(j)
    return refs


def _parts(text, refs, selected):
    local = dict(refs)
    if len(selected)==2:
        for word, pos in ORD.items():
            for suffix in (" one"," item",""):
                local[word+suffix] = {selected[pos]}
    pat = "|".join(_phrase(k) for k in sorted(local,key=lambda x:(-len(x),x)))
    if not pat:
        return []
    hits = []
    for match in re.finditer(pat,text):
        choices = local.get(match[0],local.get(match[0].replace("-"," ")))
        if not choices or len(choices)!=1:
            raise ValueError("ambiguous name")
        hits.append((match.start(),match.end(),next(iter(choices))))
    return hits


def _parallel(text,hits,selected):
    """仅接受两个对象与两个明确值构成的顺序对应。"""
    if len(hits)==2:
        a,b = hits
        if not (FILL.fullmatch(text[:a[0]]) and FILL.fullmatch(text[a[1]:b[0]])):
            raise ValueError("complex prefix")
        pair = [a[2],b[2]]
        tail = text[b[1]:]
    elif not hits and len(selected)==2:
        pair,tail = selected,text
    else:
        raise ValueError("missing pair")
    tail = re.sub(r",?\s*\brespectively[.! ]*$","",tail).strip(" ,:")
    values = re.split(r"\s*(?:,\s*(?:and\s+)?|\band\b)\s*",tail)
    if len(set(pair))!=2 or len(values)!=2 or not all(values):
        raise ValueError("non-bijective pair")
    return zip(pair,values)


def bind_parts(turns,items):
    """保留首次点名顺序与逐商品证据，不在重述时按重述顺序重新编号。"""
    refs = _dictionary(items)
    selected, pieces = [], defaultdict(list)
    for q,text in turns:
        hits = _parts(text,refs,selected)
        if re.search(r"\brespectively\b",text):
            chunks = _parallel(text,hits,selected)
        elif hits:
            if len(hits)>1 and not FILL.fullmatch(text[:hits[0][0]]):
                raise ValueError("unassigned prefix")
            chunks = []
            for n,(start,end,j) in enumerate(hits):
                stop = hits[n+1][0] if n+1<len(hits) else len(text)
                piece = (text[:start] if len(hits)==1 else "")+" "+text[end:stop]
                if re.search(r"\b(?:not|except|without|only|instead of)\s+(?:the )?$",text[:start]):
                    raise ValueError("restricted object")
                chunks.append((j,piece))
        elif not selected or PAY_ONLY.fullmatch(text):
            continue
        elif len(selected)==2 and re.fullmatch(r"(?:make )?both (?:of them )?(?:in )?[\w -]+",text):
            chunks = [(j,text) for j in selected]
        else:
            focus = [j for j in selected if q.startswith(ASK+items[j]["name"]+",")]
            if len(selected)>1 and len(focus)!=1:
                raise ValueError("unassigned reply")
            chunks = [((focus or selected)[0],text)]
        for j,piece in chunks:
            if j not in selected:
                selected.append(j)
            if not FILL.fullmatch(piece):
                pieces[j].append(piece.strip(" ,.:"))
    return [(items[j],pieces[j]) for j in selected]


def boolean_text(text,catalog):
    """仅归一化目录声明的二值属性。无字段限定的 yes 保留原意。"""
    text = re.sub(r"\bneeds\b","need",text)
    for field in sorted(next(iter(catalog.values()))["options"],key=len,reverse=True):
        values = {norm(v["options"][field]) for v in catalog.values()}
        if values=={"yes","no"}:
            yes,no = "yes","no"
        elif values=={"true","false"}:
            yes,no = "true","false"
        else:
            continue
        label = norm(field)
        key = _phrase(label)
        text = re.sub(key+r"\s*(?:to be|should be|must be|set to|=|:|is|to)\s*"
                      r"(yes|no|true|false)\b",
                      lambda m:label+" "+(yes if m[1] in ("yes","true") else no),text)
        # 由属性词形导出形容词，不按具体商品名匹配。
        if label.endswith(" resistance"):
            adjective = label[:-4]+"ant"
        elif label.endswith(("proof","enabled","compatible","resistant","wireless")):
            adjective = label
        else:
            continue
        phrase = _phrase(adjective)+r"(?!\s+(?:yes|no|true|false|same|unchanged)\b)"
        def replace(m):
            before = text[:m.start()]
            if re.search(r"\b(?:keep|same|leave|original|current)\s+(?:the )?$",before):
                return m[0]
            return label+" "+(no if m[1] else yes)
        text = re.sub(r"\b(not\s+|non[- ])?"+phrase,replace,text)
    return text


def _semantic(h,prior):
    turns = list(relevant(h))
    texts = [s for q,s in turns]
    if _operation(texts,(prior or {}).get("name"))!=EXCHANGE:
        if ((prior or {}).get("name")==EXCHANGE or any(
                re.search(r"\b(?:exchange|swap|replace|exchanging)\b",s) for s in texts)):
            return dict(oid=None,operation=EXCHANGE,read=None,choices=[],missing="other",
                        focus=None,blocked=True)
        return
    oid = target(h)
    result = dict(oid=oid,operation=EXCHANGE,read=None,choices=[],missing="item",focus=None)
    old = (prior or {}).get("kwargs",{})
    uid, profile, orders = matched(h)
    if not uid or not profile or not oid or orders[oid].get("status")!="delivered":
        return dict(result,missing="order")
    if (not texts or any(MIXED.search(s) or STOP.search(s) for s in texts)
            or old.get("order_id",oid)!=oid or (prior and prior["name"]!=EXCHANGE)
            or any(r=="agent" and a["name"] in WRITES for r,a in h)
            or len({v.lower() for r,s in h if r=="customer" for v in re.findall(r"\bW\d+\b",s,re.I)})>1):
        return dict(result,missing="other",blocked=True)
    order = orders[oid]
    try:
        rows = bind_parts(turns,order["items"])
    except ValueError:
        return result
    ids = [x["item_id"] for x,_ in rows]
    if (not 1<=len(rows)<=3 or len(set(ids))!=len(rows)
            or len({x["product_id"] for x,_ in rows})!=len(rows)
            or (len(rows)==1 and any(re.search(
                r"\b(both|two items|couple of items|another item|other items)\b",s) for s in texts))):
        return result
    if old and old.get("item_ids")!=ids:
        return dict(result,blocked=True)
    sets = []
    for x,pieces in rows:
        req = action("get_product_details",product_id=x["product_id"])
        seen = [y for a,y in records(h) if a==req]
        if not seen:
            return dict(result,read=req,missing="variant")
        cat = seen[-1]
        if not isinstance(cat,dict) or cat.get("product_id")!=x["product_id"] or not cat.get("variants"):
            return dict(result,missing="variant",blocked=True)
        variants = cat["variants"]
        sets.append(solve(x,variants,[boolean_text(s,variants) for s in pieces]))
    if any(z["blocked"] for z in sets):
        return dict(result,missing="other",blocked=True)
    focus = next((i for i,z in enumerate(sets) if not z["ids"]),None)
    if focus is None:
        focus = next((i for i,z in enumerate(sets) if len(z["ids"])>1),None)
    if focus is not None:
        x = rows[focus][0]
        result.update(missing="variant",focus=(x["name"],sets[focus]["missing"] or list(x["options"])))
        if not all(z["ids"] for z in sets) or prod(len(z["ids"]) for z in sets)>6:
            return result
    paid = order["payment_history"]
    if len(paid)!=1 or paid[0]["transaction_type"]!="payment":
        return dict(result,missing="payment",blocked=True)
    methods = _method_ids(texts,profile["payment_methods"],paid[0]["payment_method_id"],EXCHANGE,old)
    if len(methods)!=1:
        return dict(result,missing="payment")
    for combo in product(*(z["ids"] for z in sets)):
        a = action(EXCHANGE,order_id=oid,item_ids=ids,new_item_ids=list(combo),payment_method_id=methods[0])
        if ticket(h,a):
            result["choices"].append(a)
    if focus is None:
        result["missing"] = None if result["choices"] else "payment"
    return result


def semantic(h,prior=None):
    try:
        return _semantic(h,prior)
    except (TypeError,KeyError,AttributeError,IndexError,ValueError,StopIteration):
        return dict(oid=None,operation=EXCHANGE,read=None,choices=[],missing="other",focus=None,blocked=True)
