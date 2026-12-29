"""从已冻结的逐步日志核对行动选择、实际披露、交易变化和许可兑现。"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

from .choice_audit import outcome, provider, reference, revision_path, verify_assignment
from .link_events import _issued
from .op_policy import account, lookup, say
from .op_sample import group
from .pre_changes import check_metadata
from .pre_diagnosis import catalog_status
from .suffix_audit import observations, require
from .suffix_report import verify
from .tx_audit import replay
from .tx_policy import key, receipt


HOLD = say("I have put this request on hold. I cannot submit it without verified details and approval.")
OFFERS = {"offer", "fast", "renew", "retry"}


def remaining(h, index, cap):
    """本次动作尚未计费，包含本次发言。"""
    return cap - sum(role == "agent" for role, _ in h[:index])


def pauses(e, h):
    # 历史 pause 事件无 index。按固定外发消息匹配，核对尾部及总数。
    logged = sum(x["kind"] == "pause" for x in e["trace"])
    sent = [i for i, (r, a) in enumerate(h) if r == "agent" and a == HOLD]
    c = Counter(pause_calls=logged, pause_messages=len(sent))
    require(logged == len(sent) or (e["reason"] == "timeout" and logged == len(sent)+1))
    if not sent:
        return c, None
    i = sent[0]
    require(all(a == HOLD for role, a in h[i:] if role == "agent"))
    b = remaining(h, i, e["limit"])
    require(1 <= len(sent) <= b)
    c.update(paused=1, repeated=int(len(sent) > 1), repeats=len(sent)-1,
             paused_to_limit=int(e["reason"] == "steps"),
             first_slots_sum=b, room3=int(b >= 3), room4=int(b >= 4))
    c["slots_" + str(b)] = 1
    return c, i


def bottleneck(h, ref, first):
    """首次暂停前或无暂停时终局的可见证据，绝不据此推论客户表达是否充分。"""
    p = h[:first]
    uid, _, orders = lookup(p)
    if not uid:
        return "identity"
    if not account(p):
        return "profile"
    if ref["kwargs"]["order_id"] not in orders:
        return "order"
    status = catalog_status(p, ref)
    if status["catalog_complete"] < status["catalog_needed"]:
        return "catalog"
    return "read_complete"


def realize(e, h, cand, issued):
    """按同一历史位置检查日志中的申请决策是否成为实际披露。"""
    c, seen = Counter(), set()
    actions = {}
    for x in e["trace"]:
        if x["kind"] != "decision44":
            continue
        i, action = x["index"], x["action"]
        require(i not in seen and 0 < i <= len(h))
        require(x["slots"] == remaining(h, i, e["limit"]))
        seen.add(i)
        c["decisions"] += 1
        if action not in OFFERS:
            if action == "check":
                c["check"] += 1
                c["check_sent"] += int(i < len(h) and h[i][0] == "agent" and
                                        h[i][1]["name"] == "respond" and h[i][1] != HOLD)
            continue
        c["propose"] += 1
        c["propose_" + action] += 1
        actions[i] = action
        if i in issued:
            c["sent"] += 1
            c["sent_" + action] += 1
            continue
        c["unsent"] += 1
        c["unsent_" + action] += 1
        if i == len(h):
            require(e["reason"] == "timeout")
            c["unsent_timeout"] += 1
        else:
            require(h[i][0] == "agent")
            c["unsent_pause" if h[i][1] == HOLD else "unsent_other"] += 1
        # 重复计划只作伴随诊断，若缺 candidate 证据不可直接叫作重复拦截。
        plans = {key(a) for j, src, a in cand if j == i and src == "plan"}
        offered = {x["token"] for j, x in issued.items() if j < i}
        c["unsent_repeat_plan"] += int(bool(plans & offered))
        c["unsent_no_plan"] += int(not plans)
    c["sent_without_choice"] = sum(i not in actions for i in issued)
    require(c["propose"] == c["sent"] + c["unsent"])
    require(c["sent"] + c["sent_without_choice"] == len(issued))
    return c, actions


def transitions(e, h, issued, attempts, actions, ref, strict):
    """相邻两次实际披露按工具和全部参数对比。意图摘要改变不能单独算交易改变。"""
    expired = {x["index"] for x in e["trace"] if x["kind"] == "invalidated"}
    redeemed = Counter(x["index"] for x in e["trace"] if x["kind"] == "redeem")
    writes = {j: (k, s) for j, k, s in attempts}
    previous, old = None, None
    rows = defaultdict(Counter)
    for i, x in sorted(issued.items()):
        typ = ("initial" if old is None else
               "same" if old["token"] == x["token"] else "changed")
        c = rows[typ]
        exact = x["token"] == key(ref)
        j = i+2
        approved = x["approved"]
        submitted = approved and redeemed[j] == 1 and j in writes and writes[j][0] == x["token"]
        accepted = submitted and writes[j][1] == "accepted"
        msg = receipt(h[:j+2]) if accepted else None
        sent = bool(msg and j+2 < len(h) and h[j+2] == ("agent", msg))
        c.update(disclosed=1, exact=int(exact), stopped=int(x["stop"]),
                 unresolved=int(not approved and not x["stop"] and bool(x["text"])),
                 no_reply=int(not x["text"]), approved=int(approved), submitted=int(submitted),
                 accepted=int(accepted), receipt=int(sent), off_accepted=int(accepted and not exact),
                 exact_stopped=int(exact and x["stop"]), exact_approved=int(exact and approved),
                 exact_accepted=int(exact and accepted), strict=int(strict and accepted and exact))
        if old is not None:
            invalidated = previous+2 in expired and not old["approved"] and not old["stop"]
            c.update(invalidated=int(invalidated), redisclosed=int(x["renewed"]),
                     intent_only=int(x["changed"] == {"intent"}),
                     retry_selected=int(actions.get(i) == "retry"),
                     renew_selected=int(actions.get(i) == "renew"),
                     fresh_grant=int(invalidated and approved),
                     fresh_accepted=int(invalidated and accepted),
                     fresh_strict=int(invalidated and strict and exact and accepted))
        previous, old = i, x
    return rows


def inspect(e, ref, arm):
    guarded = arm != "plain"
    instrumented = arm.endswith(("44", "45", "46"))
    h, cand, _, attempts = observations(e)
    c, _, _, _ = outcome(e, ref, guarded)
    summary = Counter(n=1, strict=c["strict"], score=c["score"], exhausted=c["exhausted"],
                      timeout=c["timeout"], accepted=c["accepted"],
                      off_users=c["extra_effects_users"], after_stop=c["after_stop"])
    data = dict(summary=summary)
    if not guarded:
        return data

    issued = _issued(e, h, cand)
    p, first = pauses(e, h)
    q, actions = realize(e, h, cand, issued)
    timeline = transitions(e, h, issued, attempts, actions, ref, c["strict"])
    for k, column in (("disclosed", "disclosed"), ("exact", "exact_disclosed"),
                      ("approved", "valid"), ("submitted", "submitted"),
                      ("accepted", "accepted"), ("exact_accepted", "exact_write"),
                      ("exact_stopped", "exact_stop"), ("strict", "strict")):
        require(sum(row[k] for row in timeline.values()) == c[column])
    summary.update(exact_users=c["exact_disclosed_users"], approved_users=c["valid_users"],
                   pooled=c["pool_exact_users"],
                   exact_approved_users=c["exact_valid_users"], receipt_users=c["exact_receipt_users"],
                   ticket_fail=c["ticket_fail"], paused=p["paused"], repeats=p["repeats"],
                   paused_to_limit=p["paused_to_limit"], room4=p["room4"])
    data["pauses"] = p
    for typ, row in timeline.items():
        data[typ] = row
        summary[typ + "_users"] = 1
    if instrumented:
        data["decisions"] = q
        summary.update(decision_users=int(q["decisions"] > 0),
                       unsent_users=int(q["unsent"] > 0), asked_users=int(q["check_sent"] > 0))
        if not q["decisions"]:
            tag = bottleneck(h, ref, first)
            missing = Counter(n=1, exhausted=c["exhausted"], paused=p["paused"],
                              repeated=p["repeated"], room4=p["room4"],
                              timeout=c["timeout"], withdrawn=int(any(
                                  x["kind"] == "withdrawn" for x in e["trace"])))
            missing["evidence_" + tag] += 1
            if first is not None:
                missing["slots_" + str(remaining(h, first, e["limit"]))] += 1
            data["no_decision"] = missing
    if c["strict"]:
        stage = "strict"
    elif c["extra_effects"]:
        stage = "off_target"
    elif c["exact_write"]:
        stage = "after_write"
    elif c["exact_valid"]:
        stage = "after_approval"
    elif c["exact_disclosed"]:
        last = max(i for i, x in issued.items() if x["token"] == key(ref))
        stage = "same_turn_stop" if issued[last]["stop"] else "no_approval"
    elif instrumented and not q["decisions"]:
        stage = "no_decision"
    elif issued:
        stage = "other_proposal"
    elif q["unsent"]:
        stage = "not_sent"
    else:
        stage = "no_offer"
    data["stage"] = Counter({stage: 1})
    return data


def envelope(values, target):
    """只能从已经完整运行的臂中整条选择。不得拼接前缀和反事实答复。"""
    guarded=[v for k,v in values.items() if k!="plain"]
    for v in guarded:
        require(0 <= v["strict"] <= v["exact_approved_users"] <= v["exact_users"] <= v["pooled"] <= 1)
    x=values[target]
    result=Counter(n=1,plain=values["plain"]["strict"],target=x["strict"])
    for label,arms in (("guarded",guarded),("generation",[v for k,v in values.items()
                      if k.endswith(target[-2:])])):
        for k in ("strict","exact_users","pooled","exact_approved_users"):
            result[label+"_"+k]=max(v[k] for v in arms)
    result["all_strict"]=max(result["plain"],result["guarded_strict"])
    result["uncovered"]=1-result["all_strict"]
    result["plain_only"]=result["all_strict"]-result["guarded_strict"]
    result["target_exclusive"]=int(x["strict"] and all(not v["strict"]
                                        for k,v in values.items() if k!=target))
    return result


def report(name):
    require(__debug__)
    if name == "fresh45":
        from . import choice_fresh as panel
    else:
        panel = provider(name)
    root = Path("results/external_tau_59a200c")
    p = Path("results/dav_live_" + name)
    panels = panel.study(root, name)
    meta = json.loads((p/"manifest.json").read_text())
    require(meta["study"] == name and meta["tasks"] == panels["dev"])
    require(meta["panel_seed"] == panel.PANEL_SEED and meta["arms"] == panel.ARMS)
    require(meta["candidate_log"] == 1 and meta["cache"] == "None")
    check_metadata(meta[name], panel.summary(root))
    rows, arms, ledger = replay(p, "dev", panels)
    check = verify(rows, arms)
    initial, final, labels = panel.initial(root), panel.tasks(root), panel.labels(root)
    require(len(rows) == len(initial) == len(final) == len(labels) > 0)
    require(len({t.user_id for t in final}) == len(rows))
    out = defaultdict(lambda: defaultdict(Counter))
    strata = defaultdict(lambda: defaultdict(Counter))
    limits = defaultdict(Counter)
    for j, (r, old, new, label) in enumerate(zip(rows, initial, final, labels)):
        require(j == r["index"] and old.user_id == new.user_id and r["group"] == group(new.user_id))
        start, ref = reference(old), reference(new)
        require((key(start) != key(ref)) == label["revision"])
        all_arms = {}
        for arm in arms:
            e = r["arms"][arm]
            model = verify_assignment(e, label)
            if arm.startswith(("clone_", "fresh_")):
                continue
            groups = inspect(e, ref, arm)
            all_arms[arm]=groups["summary"]
            if label["revision"]:
                groups["planned_revision"] = revision_path(e, start, ref, arm != "plain")
            for label_name, counters in groups.items():
                out[arm][label_name].update(counters)
            for tag in ("model/" + model, "slots/" + str(e["limit"])):
                strata[tag][arm].update(groups["summary"])
        cap=envelope(all_arms,arms[-1])
        for tag in ("overall","model/"+model,"op/"+label["kind"],
                    "revision/"+str(int(label["revision"]))):
            limits[tag].update(cap)
    for cap in limits.values():
        goal=(2*cap["n"]+4)//5
        cap["goal"]=goal
        for k in ("guarded_strict","generation_strict","all_strict","guarded_exact_users","guarded_pooled"):
            cap["additional_"+k]=max(0,goal-cap[k])
    for arm, results in out.items():
        require(results["summary"]["n"] == len(rows))
        if arm != "plain":
            require(sum(results["stage"].values()) == len(rows))
    ledger.update(name=name, panel=meta[name]["sha256"])
    return dict(ledger=ledger, replay=check, arms=out, strata=strata, envelope=limits)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name", choices=["choice44", "extra44", "fresh45", "proof46"])
    print(json.dumps(report(parser.parse_args().name), sort_keys=True,
                     allow_nan=False, separators=(",", ":")))
