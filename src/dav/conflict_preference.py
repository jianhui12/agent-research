"""v36 离线原型。只允许重开同一条目的款式搜索，既有交易依赖必须不变。"""
from copy import deepcopy
import re
from .conflict_profile import Linked, matched
from .conflict_choice import question, select
from .intent_guard import adjacent, withdrawal
from .intent_scope import ticket
from .op_policy import action, records, say
from .tx_policy import key

STOP = re.compile(
    r"\?|###|[$€£]|n't\b|\b(no|not|none|never|neither|cancel|wait|pause|stop|hold|"
    r"withdraw|forget|skip|maybe|unless|if|when|except|without|until|whether|instead of|"
    r"rather than|or|either|both|avoid|anything but|refund|pay|payment|charge|credit|"
    r"gift|card|paypal|cost|price|money|less|more|cheaper|under|usd|dollars?|return|"
    r"address(?:es)?|deliver(?:y|ed|ing)?|ship(?:ping|ped|ment)?|recipient|destination|"
    r"reroute|redirect|pickup|postage|courier|another order|quantity|two shirts|add|also|before)\b"
    r"|\b(?:send|mail|post)\b[^.?!]*\bto (?:my|the|a|an|our|their|his|her|\d)")
FORM = {"modify_pending_order_items","exchange_delivered_order_items"}


def norm(s):
    return " ".join(str(s).lower().replace("’","'").split())


def contains(s, v):
    return bool(v and re.search(r"(?<!\w)"+re.escape(v)+r"(?!\w)",s))


def parse_attributes(text, variants):
    """All values from the same product, including sold-out ones, participate in interpretation."""
    vocab = {}
    for row in variants.values():
        for k,v in row.get("options",{}).items():
            vocab.setdefault(norm(v),set()).add(k)
    for word,attr in (("s","small"),("m","medium"),("l","large"),("xl","extra large")):
        if word not in vocab and attr in vocab:
            text = re.sub(rf"\bsize[ :]+{word}\b",attr,text)
    hits = {}
    masked = text
    for v in sorted(vocab,key=lambda word:(-len(word),word)):
        if not contains(masked,v):
            continue
        if len(vocab[v])!=1:
            return
        k = next(iter(vocab[v]))
        if k in hits and hits[k]!=v:
            return
        hits[k]=v
        masked = re.sub(r"(?<!\w)"+re.escape(v)+r"(?!\w)"," ",masked)
    return hits


def locate(h, q, reply):
    """Return (draft, reason). No side effects and no confirmation is granted."""
    text = norm(reply)
    if not text or withdrawal(text) or STOP.search(text):
        return None,"restricted"
    if q["field"] != "new_item_ids":
        a = select(q,reply)
        return (a,"old_option") if a and ticket(h,a) else (None,"unmatched")
    pool = [c["action"] for c in q["choices"]]
    if not pool or not all(a["name"] in FORM and ticket(h,a) and
                           len(a["kwargs"]["item_ids"])==len(a["kwargs"]["new_item_ids"])==1 for a in pool):
        return None,"unsupported"
    def fixed(a):
        return key(dict(a,kwargs={k:v for k,v in a["kwargs"].items() if k!="new_item_ids"}))
    if len(set(map(fixed,pool)))!=1:
        return None,"coupled"
    uid, profile, orders = matched(h)
    kw = pool[0]["kwargs"]
    oid = kw["order_id"]
    if not uid or oid not in profile.get("orders",[]) or oid not in orders:
        return None,"unverified"
    old = [x for x in orders[oid]["items"] if x["item_id"]==kw["item_ids"][0]]
    if len(old)!=1:
        return None,"ambiguous_item"
    pid = old[0]["product_id"]
    req = action("get_product_details",product_id=pid)
    cat = next((r for a,r in reversed(list(records(h))) if a==req),None)
    if not isinstance(cat,dict) or cat.get("product_id")!=pid:
        return None,"no_catalog"
    variants = cat["variants"]
    exact = select(q,reply)
    numbered = bool(re.search(r"\b(first|second|third|fourth|fifth|sixth|option|number|choice)\b",text)
                    or re.fullmatch(r"#?[1-6][.! ]*",text))
    if numbered:
        return (exact,"old_option") if exact else (None,"unclear_number")
    ids = {s for s in variants if contains(text,norm(s))}
    if re.search(r"\b(?:sku|item id)\b",text) and not ids:
        return None,"unknown_sku"
    if len(ids)>1 or any(s not in ids for s in re.findall(r"\b\d{3,}\b",text)):
        return None,"mixed"
    attrs = parse_attributes(text,variants)
    if attrs is None or (not attrs and not ids):
        return None,"unmatched"
    matches = []
    for sku,row in variants.items():
        if sku in kw["item_ids"] or row.get("available") is not True or (ids and sku not in ids):
            continue
        if all(norm(row["options"].get(k,""))==v for k,v in attrs.items()):
            matches.append(sku)
    if len(matches)!=1:
        return None,"multiple" if matches else "unavailable"
    b = deepcopy(pool[0])
    b["kwargs"]["new_item_ids"] = matches
    if not ticket(h,b,"brief"):
        return None,"ineligible"
    return b,"old_option" if b in pool else "fresh_sku"


def recover(h,q):
    if not adjacent(h,q) or any(r=="customer" and "###STOP###" in s for r,s in h):
        return None,"stale"
    proposals = [c["action"] for c in q["choices"]]
    rebuilt = question(h[:-2],proposals,matched)
    if not rebuilt or any(rebuilt[k]!=q[k] for k in ("ask","field","choices")):
        return None,"tampered"
    return locate(h,q,h[-1][1])


class Preference(Linked):
    """Offline use only. Never substitute a customer field selection for transaction approval."""
    def run(self,h,left):
        if self.paused or not self.pending_choice:
            return super().run(h,left)
        q, self.pending_choice = self.pending_choice, None
        if self.ticket:
            self.ticket = None
            return self.pause()
        a, decision = recover(h,q)
        self.note("preference",index=len(h),decision=decision)
        if a:
            # Skip rescoring or regrowing candidates at this step. Reuse the original ticket gate.
            from .intent_brief import Brief
            return Brief.finalize(self,h,left,a)
        if decision in ("restricted","stale","tampered","coupled"):
            return self.pause()
        return say("I could not identify a unique eligible replacement. Please restate the exact item, "
                   "size, color and material. Nothing has been submitted.")
