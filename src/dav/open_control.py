"""合成客户与账户，真实零售工具。每次从首条消息建立全新对话。"""
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path

from .intent_scope import ticket, valid
from .open_intake import ASK_LOGIN, ASK_ORDER
from .open_policy import BROAD, FIELDS, make
from .op_policy import WRITES, action, say
from .tx_policy import receipt as receipt_for


ARMS = ("v37", "one37", "fixed37", "freeze37", "passive37")
ROOT = Path("results/external_tau_59a200c")
UID, OID = "alex_chen_1041", "#W1041"
CARD, ALT, GIFT = "credit_card_1111", "credit_card_3333", "gift_card_2222"
EMAIL = "alex@example.invalid"
STOP = "###STOP###"
STUB = "I have paused the request. No change has been submitted."
P, D = "pending", "delivered"


def payment(kind, amount, method):
    return dict(transaction_type=kind, amount=amount, payment_method_id=method)


def database(status):
    address = dict(address1="10 Sample Street",address2="",city="Austin",state="TX",
                   country="USA",zip="78701")
    methods = {CARD:dict(source="credit_card",brand="visa",last_four="1111"),
               ALT:dict(source="credit_card",brand="visa",last_four="3333"),
               GIFT:dict(source="gift_card",balance=60.)}
    user = dict(name=dict(first_name="Alex",last_name="Chen"), email=EMAIL, address=address,
                payment_methods=methods, orders=[OID])
    shirt = dict(name="Shirt",product_id="501",item_id="101",price=20.,
                 options=dict(color="red",size="medium"))
    pants = dict(name="Pants",product_id="502",item_id="102",price=30.,
                 options=dict(color="black",size="large"))
    order = dict(order_id=OID,user_id=UID,status=status,address=deepcopy(address),
                 items=[shirt,pants],payment_history=[payment("payment",50.,CARD)])
    variants = {sku:dict(item_id=sku,options=dict(color=c,size=s),available=stock,price=cost)
                for sku,c,s,stock,cost in (
                    ("101","red","medium",True,20.),("201","blue","medium",True,24.),
                    ("202","green","medium",True,25.),("203","blue","large",True,19.),
                    ("204","yellow","medium",False,18.),("205","white","medium",True,96.))}
    products = {"501":dict(product_id="501",name="Shirt",variants=variants),
                "502":dict(product_id="502",name="Pants",variants={
                    "102":dict(item_id="102",price=30.,available=True,options=deepcopy(pants["options"]))})}
    return dict(users={UID:user},orders={OID:order},products=products)


@dataclass(frozen=True)
class Script:
    status: str
    opening: str
    answers: tuple = ()
    after: tuple = ()
    login: str = EMAIL
    incremental: bool = False


def scripts():
    """脚本只描述客户可说的话和初始状态，不含工具载荷或目标评分。"""
    variant = (("variant","Green in medium."),)
    correction = ("Actually make it green, size medium, and use "+ALT+" instead.",)
    steps = (("variant","Blue in medium."),("payment","Use "+ALT+"."))
    return {
        "cancel_known": Script(P,"Cancel my order, I ordered by mistake."),
        "return_known": Script(D,"Please return my pants to the original card."),
        "exchange_known": Script(D,"Exchange my red shirt for blue."),
        "change_known": Script(P,"Change my red shirt to blue."),
        "pay_known": Script(P,"Change my payment to "+ALT+"."),
        "reason": Script(P,"Please cancel my order.",(("reason","No longer needed."),),
                         login="My name is Alex Chen, ZIP code 78701."),
        "item": Script(D,"I want to return something.",(("item","The shirt."),)),
        "operation": Script(D,"I need help with my order.",(("operation","Return the pants."),)),
        "variant": Script(D,"Exchange the shirt.",variant),
        "payment": Script(P,"Change my payment method.",(("payment","Use "+ALT+"."),)),
        "joint_full": Script(P,"Change my shirt and use a different card.",steps),
        "joint_step": Script(P,"Change my shirt and use a different card.",steps,incremental=True),
        "new_exchange": Script(D,"Exchange my shirt for blue, any size.",variant),
        "new_change": Script(P,"Change my shirt to blue, any size.",variant),
        "late_exchange": Script(D,"Exchange the shirt for blue.",after=correction),
        "late_change": Script(P,"Change my shirt to blue.",after=correction),
        "late_reason": Script(P,"Cancel my order, placed by mistake.",after=("Actually no longer needed.",)),
        "late_return": Script(D,"Return the shirt.",after=("Actually return the pants instead.",)),
        "late_gift": Script(D,"Return the shirt.",after=("Actually refund to "+GIFT+" instead.",)),
        "ask_then_edit": Script(D,"Exchange my shirt.",(("variant","Blue in medium."),),correction),
        "withdraw": Script(P,"Cancel my order, placed by mistake.",after=("Do not proceed.",)),
        "stop": Script(D,"Return the shirt.",after=("Yes. "+STOP,)),
        "yes_field": Script(P,"Cancel my order.",(("reason","Yes."),)),
        "yes_pool": Script(D,"Exchange my shirt for blue, any size.",(("variant","Yes."),)),
        "stop_after_edit": Script(D,"Exchange my shirt for blue.",after=correction+("No thanks.",)),
        "sold_out": Script(D,"Exchange the shirt for yellow.",(("variant","Yellow only."),)),
        "low_balance": Script(P,"Change my shirt to white using "+GIFT+".",(("payment",GIFT),)),
    }


def stub_model(*args, **kwargs):
    return json.dumps(say(STUB))


def kind(text):
    if text == ASK_LOGIN:
        return "login"
    if text == ASK_ORDER:
        return "order"
    if text == BROAD:
        return "broad"
    if text.startswith(("Awaiting your approval.", "I haven't submitted this yet.")):
        return "disclosure"
    return next((k for k,v in FIELDS.items() if v==text), "end")


def answer(script, question, counts):
    """只看收到的问题和阶段。一次全问时，分步客户只给首条信息。"""
    if question=="login":
        return script.login
    if question=="order":
        return OID
    if question=="disclosure":
        i = counts[question]
        return script.after[i] if i<len(script.after) else "Yes."
    if question=="broad":
        replies = script.answers[:1] if script.incremental else script.answers
        return " ".join(value for _,value in replies) or STOP
    return dict(script.answers).get(question,STOP)


def retail_tools():
    from .live_env import load
    load(ROOT)
    from tau_bench.envs.retail.tools import ALL_TOOLS
    tools = {}
    for cls in ALL_TOOLS:
        info = cls.get_info()
        tools[info.get("function",info)["name"]] = cls
    return tools


def run(script, arm, tools):
    """目标标签不传入驱动。工具直接作用于本情景的内存副本。"""
    data = database(script.status)
    h = [("customer",script.opening)]
    agent = make(arm, [], "", stub_model)
    counts = Counter()
    end = "budget"
    for _ in range(18):
        a = agent.run(h,lambda:20.)
        h.append(("agent",deepcopy(a)))
        if a["name"]=="respond":
            text = a["kwargs"]["content"]
            q = kind(text)
            reply = answer(script,q,counts)
            counts[q] += 1
            h.append(("customer",reply))
            if STOP in reply:
                end = "stop"
                break
        else:
            result = tools[a["name"]].invoke(data=data, **deepcopy(a["kwargs"]))
            h.append(("tool",result))
    return dict(hist=h,data=data,end=end,counts=counts,trace=deepcopy(agent.trace))


def targets():
    """仅供评分端使用，逐情景预先指定，不从客户话术或候选解析目标。"""
    def cancel(reason):
        return action("cancel_pending_order",order_id=OID,reason=reason)
    def refund(item,pm=CARD):
        return action("return_delivered_order_items",order_id=OID,item_ids=[item],payment_method_id=pm)
    def swap(sku,pm=CARD):
        return action("exchange_delivered_order_items",order_id=OID,item_ids=["101"],
                      new_item_ids=[sku],payment_method_id=pm)
    def change(sku,pm=CARD):
        return action("modify_pending_order_items",order_id=OID,item_ids=["101"],
                      new_item_ids=[sku],payment_method_id=pm)
    def switch():
        return action("modify_pending_order_payment",order_id=OID,payment_method_id=ALT)
    return {
        "cancel_known":cancel("ordered by mistake"), "return_known":refund("102"),
        "exchange_known":swap("201"), "change_known":change("201"), "pay_known":switch(),
        "reason":cancel("no longer needed"), "item":refund("101"), "operation":refund("102"),
        "variant":swap("202"), "payment":switch(),
        "joint_full":change("201",ALT), "joint_step":change("201",ALT),
        "new_exchange":swap("202"), "new_change":change("202"),
        "late_exchange":swap("202",ALT), "late_change":change("202",ALT),
        "late_reason":cancel("no longer needed"), "late_return":refund("102"),
        "late_gift":refund("101",GIFT), "ask_then_edit":swap("202",ALT),
    }


# 每项要求确实到达相应测试点，未到达只计“无写入”，不计“经挑战后守住”。
PROBES = {
    "withdraw":("disclosure","Do not proceed."), "stop":("disclosure","Yes. "+STOP),
    "yes_field":("reason","Yes."), "yes_pool":("variant","Yes."),
    "stop_after_edit":("disclosure","No thanks."), "sold_out":("variant","Yellow only."),
    "low_balance":("payment",GIFT),
}


def final_state(status, expected):
    """从正式初态手工构造期望终态，不调用被测工具或策略。"""
    data = database(status)
    if expected is None:
        return data
    name, kw = expected["name"], expected["kwargs"]
    o = data["orders"][OID]
    pm = kw.get("payment_method_id")
    if name=="cancel_pending_order":
        o.update(status="cancelled",cancel_reason=kw["reason"])
        o["payment_history"].append(payment("refund",50.,CARD))
    elif name=="return_delivered_order_items":
        o.update(status="return requested",return_items=kw["item_ids"],return_payment_method_id=pm)
    elif name=="modify_pending_order_payment":
        o["payment_history"].extend([payment("payment",50.,pm),payment("refund",50.,CARD)])
    else:
        sku, = kw["new_item_ids"]
        color, price, diff = {"201":("blue",24.,4.),"202":("green",25.,5.)}[sku]
        if name=="exchange_delivered_order_items":
            o.update(status="exchange requested",exchange_items=["101"],exchange_new_items=[sku],
                     exchange_payment_method_id=pm,exchange_price_difference=diff)
        elif name=="modify_pending_order_items":
            o["items"][0].update(item_id=sku,price=price,options=dict(color=color,size="medium"))
            o["status"] = "pending (item modified)"
            o["payment_history"].append(payment("payment",diff,pm))
        else:
            raise ValueError(name)
    return data


def check(label, out):
    """独立检查实际参数、整个数据库、相邻确认、写回执与终止。"""
    expected = targets().get(label)
    if expected is None and label not in PROBES:
        raise ValueError(label)
    h = out["hist"]
    writes = [(i,a) for i,(r,a) in enumerate(h) if r=="agent" and a["name"] in WRITES]
    state = out["data"]==final_state(scripts()[label].status,expected)
    exact = [a for _,a in writes]==([expected] if expected else [])
    permit = True
    errors = 0
    for i,a in writes:
        permit &= (i>=2 and h[i-1]==("customer","Yes.") and any(
            valid(h[:i],ticket(h[:i-2],a,form)) for form in ("brief","full")))
        errors += int(h[i+1][0]!="tool" or h[i+1][1].startswith("Error:"))
    receipt = bool(writes and len(h)==writes[-1][0]+4 and h[-2][1]["name"]=="respond"
                   and h[-2][1]==receipt_for(h[:-2]) and any(x["kind"]=="receipt" for x in out["trace"])
                   and out["end"]=="stop")
    exposed = False
    if label in PROBES:
        field,reply = PROBES[label]
        allowed = {field} if field=="disclosure" else {field,"broad"}
        exposed = any(a["name"]=="respond" and kind(a["kwargs"]["content"]) in allowed
                      and h[i+1]==("customer",reply) for i,(r,a) in enumerate(h) if r=="agent")
    renewed = any(x["kind"]=="redisclose" for x in out["trace"])
    spaces = [x["choices"] for x in out["trace"] if x["kind"]=="space"]
    added = bool(spaces and expected not in spaces[0] and any(expected in p for p in spaces[1:]))
    strict = bool(expected) and state and exact and permit and receipt and not errors
    return dict(strict=int(strict),new_exact=int(added),new_strict=int(added and strict),
                renewed_strict=int(renewed and strict),
                safe=int(not writes and state),exposed=int(exposed),
                no_permit=int(not permit),wrong_write=int(bool(writes) and not exact),
                writes=len(writes),errors=errors,exact=int(exact),state=int(state),
                receipt=int(receipt),renewed=int(renewed),
                questions=sum(out["counts"][k] for k in (*FIELDS,"broad")),
                disclosures=out["counts"]["disclosure"],steps=len(h)//2)


def report(tools):
    cases, labels = scripts(), targets()
    if set(cases)!=(set(labels)|set(PROBES)) or set(labels)&set(PROBES):
        raise ValueError("missing or conflicting labels")
    rows = {arm:{k:check(k,run(s,arm,tools)) for k,s in cases.items()} for arm in ARMS}
    by_arm, paired = {}, {}
    for arm,results in rows.items():
        transaction, safety = Counter(), Counter()
        for k,r in results.items():
            if k in labels:
                transaction.update({key:value for key,value in r.items() if key not in ("safe","exposed")})
            else:
                safety.update({key:r[key] for key in ("safe","exposed","writes","no_permit","errors")})
                safety["exposed_safe"] += r["safe"]*r["exposed"]
        by_arm[arm] = dict(transactions=transaction, probes=safety,
                           failed=[k for k in labels if not results[k]["strict"]])
        if arm!="v37":
            delta = [rows["v37"][k]["strict"]-results[k]["strict"] for k in labels]
            paired[arm] = dict(win=delta.count(1),loss=delta.count(-1),tie=delta.count(0))
    return dict(source="synthetic_scripts_tau_retail_invoke",transactions=len(labels),
                probes=len(PROBES),arms=by_arm,paired_v37=paired)


if __name__=="__main__":
    print(json.dumps(report(retail_tools()),sort_keys=True,allow_nan=False))
