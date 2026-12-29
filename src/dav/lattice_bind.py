"""在可见的多轮对话中维护原件、属性与修订证据，不推断批准。"""
from collections import defaultdict
import re

from .lattice_spans import extract
from .open_intake import EMAIL, ZIP
from .choice_ground import CARD, COURTESY
from .intent_guard import withdrawal
from .open_space import CHANGE, EXCHANGE, PM, _method_ids


CHANGE_WORD = re.compile(r"\b(?:changes?|changing|modif\w+|switch\w*|updat\w*|replac\w*|swaps?|exchang\w*)\b")
EXCHANGE_WORD = re.compile(r"\b(?:swap\w*|exchang\w*|replac\w*)\b")
RISK = re.compile(
    r"\b(?:only if|unless|except|at most|no more than|at least|cheaper|cheapest|under|"
    r"less than|no extra|not (?:to |now|yet)|don't (?!know|remember|care about)|do not (?!know|remember)|"
    r"other order|another order|send to|shipping address|delivery address|cancel\w*|return(?:ing)?|"
    r"refuse|reject|decline|wait|pause|hold off|instead of (?:changing|exchanging)|"
    r"without (?:a |any )?(?:fee|charg\w*|pay\w*)|(?:before|after) (?:monday|tuesday|tomorrow|friday))\b|[$€£]")
SAFE_IF = re.compile(r"\bif (?:possible\b|(?:there(?:'s| is| are)|there happens to be) (?:a |any )?"
                     r"(?:price |cost )?differences?\b|you need (?:more |any )?(?:information|details)\b)")
SAME = re.compile(r"\b(?:payment method (?:used |i used |from |for |on |as )(?:for )?"
                  r"(?:(?:that|the|this|my|original) ){1,3}(?:purchase|order|transaction)|"
                  r"same (?:payment )?method|original form of payment)\b")
CORRECT = re.compile(r"\b(?:actually|correction|instead|rather than|revise\w*|meant|changed my mind)\b")
MANY = re.compile(r"\b(?:two|2|both|couple of|multiple|several) (?:the )?(?:items?|products?|replacements?)\b")
META = re.compile(r"\b(?:my (?:email|name|zip|postal)|first name|last name|order (?:number|id)|"
                  r"(?:before (?:it|they) ship\w*)|my (?:recent |pending )?order)\b")
QUESTION = re.compile(r"\b(?:you'd like|you would like|are you looking|i'd be happy to help)\b")


def turns(h):
    for i,(r,t) in enumerate(h):
        if r=="customer":
            yield i, " ".join(ZIP.sub(" ",EMAIL.sub(" ",t)).casefold().replace("’","'").split())


def operation(texts,status):
    joined=" ".join(texts)
    if not CHANGE_WORD.search(joined) or re.search(r"\bcancel\w*\b",joined):
        return None
    if re.search(r"\breturn(?:ing)?\b",joined) and not EXCHANGE_WORD.search(joined):
        return None
    if status=="pending":
        return CHANGE
    if status=="delivered" and EXCHANGE_WORD.search(joined):
        return EXCHANGE


def restricted(texts,oid):
    for text in texts:
        other={"#"+v.upper() for v in re.findall(r"\b(w\d+)\b",text,re.I)}-{oid}
        if other or withdrawal(text) or RISK.search(text) or re.search(r"\bif\b", SAFE_IF.sub(" ",text)):
            return True
    return False


def payment(texts,profile,order,op,previous):
    paid=order["payment_history"]
    if len(paid)!=1 or paid[0]["transaction_type"]!="payment":
        raise ValueError("payment history")
    original=paid[0]["payment_method_id"]
    view=[]
    for t in texts:
        t=CARD.sub(" ",t)
        if SAME.search(t) and not re.search(r"\b(?:different|other|new|another) (?:card|payment|method)",t):
            t+=" original payment method"
        view.append(t)
    methods=_method_ids(view,profile["payment_methods"],original,op,previous)
    return methods[0] if len(methods)==1 else None


def anchors(items):
    names={}
    for i,item in enumerate(items):
        for name in (item["name"].casefold(),item["item_id"]):
            if name in names or not name:
                raise ValueError("nonunique order anchor")
            names[name]=i
    labels=sorted(names,key=lambda k:(-len(k),k))
    pat="|".join(re.escape(k).replace(r"\ ",r"[\s-]+").replace(r"\-",r"[\s-]+") for k in labels)
    canon=lambda t:re.sub(r"[\s-]+"," ",t)
    index={canon(k):i for k,i in names.items()}
    if len(index)!=len(names):
        raise ValueError("ambiguous alias")
    return re.compile(r"(?<!\w)(?:"+pat+r")(?!\w)"),index,canon


def split_rows(rows,items):
    pat,index,canon=anchors(items)
    seen=set()
    chunks=[]
    for i,text in rows:
        if QUESTION.search(text):
            continue
        for line in re.split(r"(?<!\d)\.(?=\s|$)|(?<=\d)\.(?!\d)|[!?;]", text):
            line=line.strip(" ,:")
            if not line:
                continue
            matches=list(pat.finditer(line))
            hits=[index[canon(m[0])] for m in matches]
            if not hits:
                if not (META.search(line) or PM.search(CARD.sub(" ",line)) or
                        re.search(r"\b(?:price|cost) difference\b|^if there\b|^thank|^hi\b|^hello",line)):
                    chunks.append((i,None,line))
                elif PM.search(CARD.sub(" ",line)) and re.search(r"\b(?:color|size|storage|material|instead)\b",line):
                    chunks.append((i,None,line))
                continue
            if any(re.search(r"\b(?:leave|keep) (?:the )?$",line[:m.start()]) and
                   re.match(r" (?:unchanged|as (?:it is|is))\b",line[m.end():]) for m in matches):
                raise ValueError("excluded item")
            if re.search(r"\b(?:not|except|without|instead of|rather than) (?:the )?$",line[:matches[0].start()]):
                raise ValueError("negative scope")
            seen.update(hits)
            for j,(m,k) in enumerate(zip(matches,hits)):
                if j and hits[j-1]==k:
                    continue
                end=next((n.start() for n,b in zip(matches[j+1:],hits[j+1:]) if b!=k),len(line))
                before=line[:m.start()] if not j else ""
                # 允许前置形容词，移除身份、交易动作和标点，不在两个商品之间复制约束。
                before=re.split(r"\b(?:i'd like|i want|i need|please|i prefer|request|change|exchange|swap|replace|for)\b",before)[-1]
                if META.search(before) or re.search(r"\b(?:i'm|order|hi|hello|correction)\b",before):
                    before=""
                tail=pat.sub(" ",line[m.end():end])
                piece=before+" "+tail
                piece=re.sub(r"[(]\s*[)]|#?w\d+\b"," ",piece)
                piece=re.sub(r"\b(?:in|on|from|of|to) (?:my |the |that )?(?:recent |pending )?(?:order|purchase)\b"," ",piece)
                piece=re.sub(r"(?:,? and |, |^)(?:i'd like to |please )?(?:use |charge |refund )?(?:the |my )?"
                             r"(?:same |original )?(?:payment method|card i used|credit card|gift card|paypal)\b"
                             r"(?: (?:from|for|on) (?:that |this |my )?(?:order|purchase))?"," ",piece)
                chunks.append((i,k,piece))
    return sorted(seen),chunks


def surface(piece):
    piece=COURTESY.sub(" ",piece)
    piece=re.sub(r"#?\bw\d+\b|\bbefore (?:it|they) ship(?:s)?\b"," ",piece)
    piece=re.sub(r"\bsd card for storage\b","sd card storage",piece)
    piece=re.sub(r"\bcompatible with (\w+) stovetops?\b",r"stovetop compatibility \1",piece)
    piece=re.sub(r"\b(?:i'd like (?:it|them) |and |, )waterproof$"," to be waterproof",piece)
    piece=re.sub(r"^(?:okay, )?here are the items with their new specifications\s*:\s*","",piece)
    s=re.sub(r"\b(?:i have a (?:small )?correction|i'd like to request|i would like to request|"
             r"i need to make (?:some |a few )?changes|i received|a couple of items|"
             r"(?:for )?any (?:difference in price|price difference)|as well|out for|"
             r"suitable for|connected via|powered by|in terms of|very|colored|coloured|tall|thick|long|"
             r"however|but|as for|could you help me with that|specifically|same as before)\b"," ",piece)
    s=re.sub(r"\b(?:keeping|keep) the rest of my preferences the same\b","keep the rest the same",s)
    return " ".join(s.strip(" ,.-:").split())


def bind(items,selected,cats,chunks,local=False,after=None):
    """未点名的片段只投影到唯一能完整解释该片段的商品。"""
    events=defaultdict(list)
    unresolved=set()
    for i,k,piece in chunks:
        s=surface(piece)
        if not s:
            continue
        found=[]
        for j in selected if k is None else [k]:
            row=extract(s,items[j],cats[j])
            if row["evidence"]:
                found.append((j,row))
        if k is None:
            strict=[(j,r) for j,r in found if not r["unknown"] and not r["conflicts"]]
            if len(strict)==1:
                found=strict
            elif strict and all(all(e["kind"]=="keep_rest" for e in r["evidence"]) for _,r in strict):
                unresolved.add(i)
                continue
            elif not any(r["fixed"] or r["conflicts"] or r["keep"] or r["free"] for _,r in found):
                # 无商品指向的寒暄不作为属性。残留的比较、否定、数字和改口要求必须解决。
                if (after is not None and i>after or
                        re.search(r"\b(?:i (?:want|need|prefer)|i'd like) (?!to |help\b)",s) or
                        re.search(r"\b(?:not|never|without|only|instead|must|more|less|except)\b|\d",s)):
                    unresolved.add(i)
                continue
            else:
                unresolved.add(i)
                continue
        for j,r in found:
            events[i].append((j,r,s))
    active=max(events,default=-1)
    state={j:{} for j in selected}
    doubt={j:set() for j in selected}
    unknown=set()
    for i,rows in sorted(events.items()):
        if local and i!=active:
            continue
        batch=defaultdict(lambda:defaultdict(set))
        bad=defaultdict(set)
        touched=set()
        for j,r,s in rows:
            touched.add(j)
            bad[j].update(r["conflicts"])
            if r["unknown"]:
                bad[j].add("*")
            for key,v in r["fixed"].items():
                batch[j][key].add(v)
            for key in r["keep"]:
                batch[j][key].add(items[j]["options"][key])
            for key in r["free"]:
                batch[j][key].add(None)
            if any(e["kind"]=="keep_rest" for e in r["evidence"]):
                for key,v in items[j]["options"].items():
                    if key not in state[j] and key not in batch[j]:
                        state[j][key]=(v,i)
        for j in touched:
            for key,values in batch[j].items():
                if len(values)!=1:
                    bad[j].add(key)
                elif (key in state[j] and state[j][key][1]!=i and
                      state[j][key][0] not in values and key not in doubt[j] and
                      not (after is not None and i>after) and
                      not any(CORRECT.search(s) for a,_,s in rows if a==j)):
                    bad[j].add(key)
                else:
                    state[j][key]=(next(iter(values)),i)
                    doubt[j].discard(key)
            doubt[j].update(bad[j]-{"*"})
            if "*" in bad[j]:
                unknown.add(j)
            elif set(batch[j])==set(items[j]["options"]):
                unknown.discard(j)
    if unresolved and any(not all(k in state[j] and state[j][k][1]>max(unresolved)
                                  for k in items[j]["options"]) for j in selected):
        unknown.update(selected)
    for j in unknown:
        doubt[j].add("*")
    return state,doubt
