"""按商品目录解释客户属性。只计算候选，不选择付款方式或签发许可。"""
from collections import defaultdict
import re
from unicodedata import normalize


STOP = re.compile(r"###|[$€£]|n't\b|\b(?:unless|if|until|provided|depending|otherwise|"
                  r"cheaper|cheapest|expensive|lowest|highest|budget|maximum|minimum|"
                  r"under|below|above|at most|at least|less than|more than|up to|"
                  r"dollars?|usd|costs?|price limit|no more|withdraw|hold off|"
                  r"never mind|nevermind|wait|stop|cancel|neither|except|without|avoid|"
                  r"do not|not only|maybe|perhaps|either|whichever|more expensive|"
                  r"within|less expensive|over|at no|no extra|as long as)\b")
UNITS = {"inches":"in","inch":"in","centimeters":"cm","centimeter":"cm",
         "millimeters":"mm","millimeter":"mm","meters":"m","meter":"m",
         "kilograms":"kg","kilogram":"kg","grams":"g","gram":"g","feet":"ft",
         "pounds":"lb","lbs":"lb","pound":"lb","liters":"l","liter":"l",
         "milliliters":"ml","milliliter":"ml","millilitres":"ml","millilitre":"ml",
         "gigabytes":"gb","terabytes":"tb","ounces":"oz","ounce":"oz"}
SIZES = {"s":"small","m":"medium","l":"large","xl":"extra large","xs":"extra small"}
# 剩余的实词不能静默丢弃，否则陌生颜色可能与可识别的尺寸变更一起漏过。
FUNCTION = set("""i we my your me our it a an the this that these those them one ones
want would like need looking prefer please thanks thank you hi hello can could help
to into at in for on of as with is are was were be have has had get got bought ordered
from exchange exchanging swap replace replacement change changing modify switch update
make instead actually meant rather than and but also just only still now then
new old current original currently same stay stays keep keeping kept leave leaving
unchanged everything else rest all other options option features feature specifications
specs item items product version variant model order different another any exactly
should remain remains set use using pay payment difference card credit gift refund
method charge price used go back yes size color colour fit id number
there pair pairs some something bigger larger smaller made little bit too big
small tight loose recently received got wrong correct prefer better having was
has please could tell sure ok okay fine try thanks thank hi hello indeed
specifically same ones looking still find these both two right now""".split())


def _norm(value):
    s = normalize("NFKC",str(value)).lower().replace("’","'").replace("×","x")
    s = s.replace("colour","color").replace("_"," ").replace("i'd","i would")
    s = re.sub(r'(?<=\d)["″]',"in",s)
    s = re.sub(r"(?<=\d)\s*x\s*(?=\d)","x",s)
    s = re.sub(r"(?<=\d)[ -]*("+ "|".join([*UNITS,"cm","mm","kg","gb","tb","ml","oz","lb",
               "in","ft","hz","mhz","ghz","mah","w","l","m","g"])+r")\b",
               lambda m:UNITS.get(m[1],m[1]),s)
    return " ".join(s.replace("-"," ").split())


def _pat(value):
    return r"(?<!\w)"+re.escape(value)+r"(?!\w)"


def _result(ids=(),missing=(),blocked=False):
    return dict(ids=sorted(ids),missing=sorted(missing),blocked=blocked)


def _solve(item,variants,turns):
    base = {k:_norm(v) for k,v in item["options"].items()}
    keys = {_norm(k):k for k in base}
    if not base or len(keys)!=len(base) or not all(keys) or not all(base.values()):
        return _result(blocked=True)
    values = defaultdict(set)
    rows = {}
    for sku,row in variants.items():
        opts = {k:_norm(v) for k,v in row["options"].items()}
        if (not isinstance(sku,str) or not sku or set(opts)!=set(base)
                or not all(opts.values()) or any(v is None for v in row["options"].values())):
            return _result(blocked=True)
        rows[sku] = opts
    for row in [base,*rows.values()]:
        for k,v in row.items():
            values[v].add((k,v))
    for short,long in SIZES.items():
        if short not in values and long in values:
            values[short] = {(k,v) for k,v in values[long] if "size" in _norm(k)}
    # 数字省略单位时，只接受有字段引导且可唯一还原的值。
    for word,pairs in list(values.items()):
        number = re.fullmatch(r"(\d+(?:\.\d+)?)[a-z]+",word)
        if number:
            values[number[1]].update(pairs)
    tokens = sorted((v for v in values if values[v]),key=lambda x:(-len(x),x))
    pattern = re.compile("|".join(map(_pat,tokens)))
    keypat = re.compile("|".join(map(_pat,sorted(keys,key=len,reverse=True))))
    desired, free, gaps, code = dict(base), set(), set(), None
    for turn in turns:
        if not isinstance(turn,str):
            return _result(blocked=True)
        text = _norm(re.sub(r"\b(?:gift_card|credit_card|paypal)_\w+|\b[\w.+-]+@[\w.-]+|#?W\d+\b",
                            " ",turn,flags=re.I))
        if STOP.search(text) or re.fullmatch(r"(?:no|no thanks)[.! ]*",text):
            return _result(blocked=True)
        text = re.sub(_pat(_norm(item["name"]))," ",text)
        hit = re.findall(r"\bsku\s*(?:id\s*)?[#: ]*([\w]+)",text)
        if hit:
            known = [s for s in rows if _norm(s) in hit]
            if len(known)!=1 or len(set(hit))!=1:
                return _result(blocked=True)
            code = known[0]
            desired, free, gaps = dict(rows[code]),set(),set()
            text = re.sub(r"\bsku\s*(?:id\s*)?[#: ]*([\w]+)"," ",text)
        positives, negative = defaultdict(list),defaultdict(set)
        keep, any_field, named, unclear = set(), set(), set(), set()
        for m in keypat.finditer(text):
            k = keys[m[0]]
            named.add(k)
            left,right = text[:m.start()],text[m.end():]
            if re.search(r"\bany\s*$",left) or re.match(r"\s*[:=]?\s*any\b",right):
                any_field.add(k)
            elif (re.search(r"\b(?:keep|leave|same|original|keeping)\s+(?:the |my )?$",left)
                  or re.match(r"\s+(?:(?:stays?|remains?|is|the)\s+)*(?:same|unchanged)\b",right)):
                keep.add(k)
        marks = list(text)
        for m in pattern.finditer(text):
            left = text[:m.start()]
            candidates = values[m[0]]
            label = next((keys[key] for key in sorted(keys,key=len,reverse=True) if re.search(
                _pat(key)+r"\s*(?:to|is|of|in|:|=)?\s*$",left)),None)
            if m[0] in ("yes","no","true","false") and not label:
                if m[0]!="yes" or not re.fullmatch(r"\s*",left):
                    unclear.update(k for k,_ in candidates)
                continue
            if label:
                candidates = {(k,v) for k,v in candidates if k==label}
            if len(candidates)!=1:
                unclear.update(k for k,_ in values[m[0]])
                if label:
                    unclear.add(label)
            else:
                k,v = next(iter(candidates))
                if m[0].isdigit() and v!=m[0] and not label:
                    unclear.add(k)
                elif re.search(r"\b(?:not|instead of|rather than)\s+(?:the )?$",left):
                    negative[k].add(v)
                else:
                    positives[k].append((v,m.start(),m.end()))
            marks[m.start():m.end()] = " "*(m.end()-m.start())
        if len(re.findall(r"\bnot\b",text))>sum(map(len,negative.values())):
            return _result(blocked=True)
        rest = keypat.sub(" ","".join(marks))
        unseen = set(re.findall(r"\b[\w.]+\b",rest))-FUNCTION-{"not","or"}
        if unseen:
            unnamed = set(base)-set(positives)-keep-any_field
            unclear.update((named-set(positives)-keep-any_field) or unnamed or set(base))
        if re.search(r"\bor\b",text):
            unclear.update(set(positives) or base)
        if re.search(r"\b(?:different|change|new|another)\b",text):
            unclear.update(named-set(positives)-keep-any_field)
        if re.search(r"\b(?:bigger|larger|smaller|too big|too small|tight|loose)\b",text):
            dimensions = {k for k in base if re.search(
                r"\b(size|capacity|volume|storage|memory|length|height|width|diameter)\b",_norm(k))}
            sizes = (dimensions & named) or (dimensions & set(positives)) or dimensions
            if not sizes or not any(any(v!=base[k] for v,_,_ in positives[k]) for k in sizes):
                unclear.update(sizes or base)
            larger = re.search(r"\b(?:bigger|larger|too small|tight)\b",text)
            smaller = re.search(r"\b(?:smaller|too big|loose)\b",text)
            for k in sizes:
                scale = ("extra small","small","medium","large","extra large")
                for v,_,_ in positives[k]:
                    if v==base[k]:
                        continue
                    if v in scale and base[k] in scale:
                        sign = scale.index(v)-scale.index(base[k])
                    else:
                        num = re.fullmatch(r"(\d+(?:\.\d+)?)([a-z]*)",v)
                        ref = re.fullmatch(r"(\d+(?:\.\d+)?)([a-z]*)",base[k])
                        if not num or not ref or num[2]!=ref[2]:
                            unclear.add(k)
                            continue
                        sign = float(num[1])-float(ref[1])
                    if (larger and sign<=0) or (smaller and sign>=0):
                        unclear.add(k)
        for k in named-set(positives)-keep-any_field:
            if any(base[k] in pair for pair in (("yes","no"),("true","false"))):
                unclear.add(k)
        for k in base:
            found = positives[k]
            if len(found)>1 and found[0][0] in (base[k],desired[k]) and re.search(
                    r"\b(?:to|for|into|with)\b",text[found[0][2]:found[1][1]]):
                found = found[1:]
            wanted = {v for v,_,_ in found}
            if k in keep:
                wanted.add(base[k])
            if (len(wanted)>1 or (wanted and k in any_field) or
                    (negative[k] and (not wanted or negative[k]&wanted)) or
                    (hit and wanted and desired[k] not in wanted)):
                unclear.add(k)
            if k in unclear:
                continue
            if wanted or k in any_field:
                gaps.discard(k)
                if not hit:
                    code = None
                if wanted:
                    desired[k] = wanted.pop()
                    free.discard(k)
                else:
                    free.add(k)
        gaps.update(unclear)
    if gaps:
        return _result(missing=gaps)
    changed = free | {k for k in base if desired[k]!=base[k]}
    if not changed:
        return _result(missing=base)
    ids = [s for s,row in rows.items() if s!=item["item_id"] and row!=base
           and (not code or s==code) and variants[s].get("available") is True
           and all(row[k]==v for k,v in desired.items() if k not in free)]
    if len({tuple(sorted(rows[s].items())) for s in ids})!=len(ids):
        return _result(blocked=True)
    return _result(ids) if ids else _result(missing=changed)


def solve(item,variants,turns):
    """目录每项含 options/available。只有明确的 any 可以返回多个不同规格。"""
    try:
        return _solve(item,variants,turns)
    except (TypeError,AttributeError,KeyError,ValueError):
        return _result(blocked=True)
