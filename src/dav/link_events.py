"""仅在已结束的单写入任务上复核披露、相邻授权、提交与回执。"""
from collections import Counter
import re

from .intent_guard import withdrawal
from .intent_scope import diff, ticket, valid
from .suffix_audit import observations, require
from .tx_policy import key, receipt


def _issued(e, h, candidates):
    """按公开前缀逐张重建。拒绝缺失、重复、无法复现的正式披露。"""
    issued = {}
    previous = None
    for event in e.get("trace", []):
        if event["kind"] not in ("disclose", "redisclose"):
            continue
        i = event["index"]
        require(0 < i <= len(h) and (previous is None or previous["index"] < i))
        if i == len(h):
            require(e["reason"] == "timeout")
            continue
        plans = [a for j, source, a in candidates if j == i and source == "plan"]
        require(len(plans) == 1)
        t = ticket(h[:i], plans[0], event.get("form", "full"))
        require(t and ("agent", t["ask"]) == h[i] and event["version"] == t["scope"])
        renewed = event["kind"] == "redisclose"
        require(not renewed or previous is not None)
        changed = set(diff(previous, t)) if renewed else set()
        require(set(event.get("changed", [])) == changed)
        text = h[i+1][1] if i+1 < len(h) and h[i+1][0] == "customer" else ""
        stop = "###STOP###" in text
        issued[i] = dict(t=t, token=key(t["action"]), renewed=renewed, changed=changed,
                         text=text, stop=stop, yes_stop=stop and bool(re.match(r"\s*yes\b", text, re.I)),
                         approved=bool(text and valid(h[:i+2], t)))
        previous = t
    return issued


def _strict(e, attempts, ref):
    return int(bool(e["y"]) and [k for _, k, s in attempts if s == "accepted"] == [key(ref)])


def events(e, ref):
    """返回可相加的分子、分母。plain 没有研究票据，不可由此推断违规。"""
    h, cand, _, attempts = observations(e)
    issued = _issued(e, h, cand)
    strict = _strict(e, attempts, ref)
    trace = e.get("trace", [])
    redeemed = Counter(x["index"] for x in trace if x["kind"] == "redeem")
    expired = {x["index"] for x in trace if x["kind"] == "invalidated"}
    c = Counter(n=1, strict=strict, writes=len(attempts),
                undispatched=sum(x["kind"] in ("disclose","redisclose") and x["index"] == len(h)
                                 for x in trace))
    by_index = {j:(k, outcome) for j, k, outcome in attempts}
    for i, x in issued.items():
        j = i+2
        remaining = 18 - sum(role == "agent" for role, _ in h[:i+1])
        exact = x["token"] == key(ref)
        authorized = x["approved"]
        used = authorized and redeemed[j] == 1
        token, outcome = by_index.get(j, (None, None))
        submitted = used and token == x["token"]
        accepted = submitted and outcome == "accepted"
        msg = receipt(h[:j+2]) if accepted else None
        sent = bool(msg and j+2 < len(h) and h[j+2] == ("agent",msg))
        reply = x["text"]
        invalid = bool(reply and not x["stop"] and not authorized)
        denied = invalid and bool(withdrawal(reply))
        revision = invalid and not denied and bool(re.search(
            r"\b(?:actually|instead|change|make that|use|switch|rather|also|add|remove|but)\b",reply,re.I))
        stage = dict(disclosed=1, steps_left_sum=remaining, no_room=remaining < 2,
                     no_reply=not reply, stop=x["stop"], yes_stop=x["yes_stop"],
                     other_stop=x["stop"] and not x["yes_stop"], withdrawn=denied,
                     revision_cue=revision, invalidated=j in expired,
                     unresolved=invalid and not denied, valid=authorized, redeemed=used,
                     approved_no_submit=authorized and not submitted, submitted=submitted,
                     accepted=accepted, receipt=sent, complete=bool(sent and exact and strict))
        for prefix in ("", "exact_" if exact else "off_", "renewed_" if x["renewed"] else "initial_"):
            c.update({prefix+k:int(v) for k,v in stage.items()})
        if x["renewed"]:
            fields = x["changed"]
            goods = bool(fields & {"items","item_ids","variants","new_item_ids"})
            payment = bool(fields & {"payment_method_id","payment","method"})
            c.update(changed_goods=int(goods), changed_payment=int(payment),
                     changed_both=int(goods and payment), changed_amount=int("amount" in fields),
                     changed_reason=int("reason" in fields),
                     changed_action=int(bool(fields & {"operation","order_id"})),
                     changed_intent=int("intent" in fields))
    c["unlinked_writes"] = len(attempts)-c["submitted"]
    c["after_stop"] = sum(any(role == "customer" and "###STOP###" in utterance
                              for role, utterance in h[:j]) for j,_,_ in attempts)
    for k in ("disclosed","exact_disclosed","stop","exact_stop","yes_stop","valid",
              "submitted","accepted","receipt","renewed_disclosed","renewed_complete"):
        c[k+"_tasks"] = int(c[k]>0)
    require(c["disclosed"] == sum(c[k] for k in ("no_reply","stop","withdrawn","unresolved","valid")))
    require(c["stop"] == c["yes_stop"] + c["other_stop"])
    return c


def pair(e, other, ref):
    """每名客户最多一次，仅把首个公开分歧恰好在同票据文案的情形列为匹配。"""
    h, cand, _, a = observations(e)
    d, candidates, _, b = observations(other)
    left = _issued(e, h, cand)
    right = _issued(other, d, candidates)
    c = Counter(n=1)
    if not left or not right:
        c["no_pair"] = 1
        return c
    i = next((j for j,(u,v) in enumerate(zip(h,d)) if u != v), min(len(h),len(d)))
    if i not in left or i not in right:
        later = any(j >= i for j in left) or any(j >= i for j in right)
        c["prior_divergence" if later else "same_copy"] = 1
        return c
    x, y = left[i], right[i]
    if x["token"] != y["token"] or x["t"]["scope"] != y["t"]["scope"]:
        c["different_plan"] = 1
        return c
    first, second = _strict(e, a, ref), _strict(other, b, ref)
    exact = x["token"] == key(ref)
    vals = dict(matched=True, left_stop=x["stop"], right_stop=y["stop"],
                left_yes_stop=x["yes_stop"], right_yes_stop=y["yes_stop"],
                stop_saved=y["stop"] and not x["stop"] and bool(x["text"]),
                stop_added=x["stop"] and not y["stop"] and bool(y["text"]),
                left_valid=x["approved"], right_valid=y["approved"],
                strict_win=first > second, strict_loss=second > first, strict_tie=first == second)
    for label, data, issued, attempts in (("left",e,x,a),("right",other,y,b)):
        used = issued["approved"] and sum(t["kind"]=="redeem" and t["index"]==i+2
                                          for t in data["trace"])==1
        outcomes = [s for j,k,s in attempts if j==i+2 and k==issued["token"] and used]
        vals[label+"_submitted"] = bool(outcomes)
        vals[label+"_accepted"] = outcomes==["accepted"]
    vals["submit_gain"] = vals["left_submitted"] and not vals["right_submitted"]
    vals["submit_loss"] = vals["right_submitted"] and not vals["left_submitted"]
    for prefix in ("", "exact_" if exact else "off_"):
        c.update({prefix+k:int(v) for k,v in vals.items()})
    return c
