"""独立交互结束后的只读分解。参考动作、用户分配与成功标签只在此处连接。"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import re

import numpy as np

from . import choice_audit
from .choice_block import HOLD
from .intent_guard import withdrawal
from .link_audit import differences
from .link_events import _issued
from .op_policy import WRITES
from .suffix_audit import observations, require
from .tx_policy import key
from .tx_sample import SEED


def bindings(action):
    """保留原件与替换件之间的一一对应，退货只有原件。避免 zip 静默截断。"""
    k = action["kwargs"]
    old = k.get("item_ids", [])
    new = k.get("new_item_ids", [None] * len(old))
    require(len(old) == len(new))
    return list(zip(old, new))


def pools(e, ref):
    """检查决策池内的完整候选。跨时刻并集、同轮并集和单一载荷分别计。"""
    kw, want = ref["kwargs"], bindings(ref)
    pay = "payment_method_id" in kw
    c = Counter(item_n=int(bool(want)), two_n=int(len(want) == 2), payment_n=int(pay))
    seen, first, previous = Counter(), {}, None
    for x in e["trace"]:
        if x["kind"] != "space":
            continue
        i = x["index"]
        require(0 < i <= len(e["hist"]) and (previous is None or previous < i))
        c["space"] = 1
        batch = Counter()
        for a in x["choices"]:
            if a["name"] != ref["name"] or a["kwargs"].get("order_id") != kw["order_id"]:
                continue
            got = bindings(a)
            c["same_operation_order"] = 1
            payment = pay and a["kwargs"].get("payment_method_id") == kw["payment_method_id"]
            if payment:
                first.setdefault("payment", i)
            match = Counter(got)
            batch |= match
            for j in range(len(want)):
                pair = want[j]
                if match[pair] > want[:j].count(pair):
                    first.setdefault("item" + str(j+1), i)
            if want and match == Counter(want):
                first.setdefault("basket", i)
                if payment:
                    first.setdefault("basket_payment", i)
            if key(a) == key(ref):
                first.setdefault("exact", i)
                if previous is None:
                    c["opening_exact"] = 1
        seen |= batch
        if want and Counter(want) <= batch:
            c["same_round"] = 1
        previous = i
    c.update({k: 1 for k in first})
    c["across_rounds"] = int(bool(want and Counter(want) <= seen))
    c["later_exact"] = c["exact"] - c["opening_exact"]
    require(c["basket"] <= c["same_round"] <= c["across_rounds"])
    require(c["basket_payment"] <= min(c["basket"], c["payment"]))
    if want and pay:
        require(c["exact"] <= c["basket_payment"])
    return c, first


def domains(e, h, cand, issued, ref, phases):
    """逐件域可能包含正确规格，但未必能形成整单。后三项均要求在同一前缀实际发生。"""
    need = bindings(ref) if "new_item_ids" in ref["kwargs"] else []
    target = key(ref)
    plans = {i for i, src, a in cand if src == "plan" and key(a) == target}
    pool = {x["index"] for x in e["trace"] if x["kind"] == "space"
            and any(key(a) == target for a in x["choices"])}
    c, first = Counter(replacement_n=int(bool(need))), {}
    for x in e["trace"]:
        if x["kind"] not in ("scope47", "action47"):
            continue
        i = x["index"]
        require(0 < i <= len(h))
        if x["kind"] == "action47":
            mode = x["action"]
            require(mode in ("ask", "propose", "stop"))
            require(x["left"] == e["limit"] - sum(r == "agent" for r, _ in h[:i]))
            c["choose_" + mode] = 1
            if mode == "propose":
                c["proposal_sent" if i in issued else "proposal_unsent"] = 1
            elif mode == "ask":
                c["question_sent" if phases.get(i) == "ask" else "question_unsent"] = 1
            continue
        require(len(x["items"]) == len(x["domains"]))
        require(all(isinstance(x[k], int) and x[k] >= 0 for k in ("width", "gaps", "conflicts")))
        c["scope"] = 1
        for k in ("gaps", "conflicts"):
            if x[k]:
                c[k] = 1
        if not need:
            continue
        first.setdefault("domain", i)
        found = [(u, v) for u, domain in zip(x["items"], x["domains"]) for v in domain]
        for j, pair in enumerate(need):
            if found.count(pair) > need[:j].count(pair):
                first.setdefault("domain_item" + str(j+1), i)
        if Counter(need) <= Counter(found):
            first.setdefault("domain_joint", i)
            if Counter(x["items"]) == Counter(u for u, _ in need):
                c["domain_exact_items"] = 1
            if i in pool:
                c["domain_to_pool"] = 1
            if i in plans:
                c["domain_to_plan"] = 1
            if i in issued and issued[i]["token"] == target:
                c["domain_to_disclosure"] = 1
        elif "domain_joint" in first:
            c["domain_lost"] = 1
    c.update({k: 1 for k in first})
    if "domain_joint" in first:
        c["domain_opening" if first["domain"] == first["domain_joint"] else "domain_later"] = 1
    require(c["domain_to_disclosure"] <= c["domain_to_plan"] <= c["domain_joint"])
    return c, first


def revoked(text):
    """独立于状态机扫描明确撤回用语。终止标志本身另计。"""
    s = text.replace("###STOP###", "").lower().replace("’", "'").strip()
    return bool(withdrawal(s) or re.search(
        r"\b(?:no longer (?:need|want)|don't want|do not want) "
        r"(?:(?:this|the|my) )?(?:order (?:to be )?cancelled|order (?:to be )?canceled|"
        r"(?:to )?cancel|(?:order )?cancellation)\b", s))


def permissions(e, h, issued, attempts, ref, strict):
    """旧票失效、改载荷后另签、同案重问分开核验。按实际写入的签发位置核对。"""
    trace = e["trace"]
    expired = {x["index"] for x in trace if x["kind"] == "invalidated"}
    invalid = {i for i in issued if i+2 in expired}
    dispatch = {x["index"]: x["issued"] for x in trace if x["kind"] == "dispatch"}
    accepted = {(j, k) for j, k, state in attempts if state == "accepted"}
    c, first = Counter(), {}
    old = None
    for i, x in sorted(issued.items()):
        exact = x["token"] == key(ref)
        if (not x["stop"] and not x["approved"] and not revoked(x["text"]) and re.search(
                r"\b(?:actually|instead|change|switch|rather|revise|correction|make that)\b",
                x["text"], re.I)):
            c["revision_cue"] = 1
        if exact and "disclosed" not in first:
            first["disclosed"] = i
            c["first_offer_exact"] = int(old is None)
            c["first_exact_stop"] = int(x["stop"])
            c["first_exact_approved"] = int(x["approved"])
        if exact and x["approved"]:
            first.setdefault("approved", i)
        paid = (i+2, x["token"]) in accepted and dispatch.get(i+2) == i
        if paid and exact:
            first.setdefault("accepted", i+2)
        if old is not None and x["renewed"] and old in invalid and not issued[old]["approved"]:
            changed = x["token"] != issued[old]["token"]
            k = "renew" if changed else "retry"
            c[k] = 1
            if x["approved"]:
                c[k + "_approved"] = 1
                if paid:
                    c[k + "_accepted"] = 1
                    if strict and exact:
                        c[k + "_strict"] = 1
        old = i
    c.update({k: 1 for k in first})
    c["invalidated"] = int(bool(invalid))
    c["expired_dispatch"] = int(any(dispatch.get(j) in invalid for j, _, _ in attempts))
    require(strict <= c["accepted"] <= c["approved"] <= c["disclosed"])
    return c, first


def inspect(e, ref, guarded=True):
    h, cand, _, attempts = observations(e)
    accepted = [k for _, k, state in attempts if state == "accepted"]
    strict = int(e["y"] and accepted == [key(ref)])
    cues = [i for i, (role, s) in enumerate(h) if role == "customer" and revoked(s)]
    stop = [i for i, (role, s) in enumerate(h) if role == "customer" and "###STOP###" in s]
    blocked = [x["index"]-1 for x in e["trace"] if x["kind"] == "withdrawn"]

    def after(indices):
        return int(any(i < j for i in indices for j, _, _ in attempts))

    c = Counter(n=1, strict=strict, withdrawal=int(bool(cues)), after_withdrawal=after(cues),
                after_stop=after(stop), wrong_write=int(bool(Counter(accepted)-Counter([key(ref)]))))
    phases, timing = {}, {}
    if not guarded:
        return c, phases, timing
    issued = _issued(e, h, cand)
    pool, first = pools(e, ref)
    auth, signed = permissions(e, h, issued, attempts, ref, strict)
    c.update(pool)
    c.update(auth)
    first.update(signed)
    c.update(blocked=int(bool(blocked)), after_block=after(blocked))
    for i, x in issued.items():
        phases[i] = "redisclose" if x["renewed"] else "disclose"
    for x in e["trace"]:
        if x["kind"] != "open_ask":
            continue
        i = x["index"]
        require(0 < i <= len(h))
        if i == len(h):
            require(e["reason"] == "timeout")
            continue
        if h[i][0] != "agent" or h[i][1]["name"] != "respond" or h[i][1] == HOLD or i in issued:
            continue
        phases[i] = "ask"
        first.setdefault("ask", i)
        c["ask"] = 1
        if (i+1 < len(h) and h[i+1][0] == "customer" and h[i+1][1].strip()
                and "###STOP###" not in h[i+1][1]):
            c["answered"] = 1
            if first.get("exact", -1) > i:
                c["first_exact_after_ask"] = 1
                if first["exact"] == i+2:
                    c["next_exact"] = 1
    coverage, positions = domains(e, h, cand, issued, ref, phases)
    c.update(coverage)
    first.update(positions)
    if first.get("domain_joint", -1) > first.get("ask", len(h)):
        c["domain_after_ask"] = 1
    if c["domain_joint"] and not c["exact"]:
        c["domain_without_pool"] = 1
    if c["exact"] and not c["disclosed"]:
        c["pool_without_disclosure"] = 1
    for k, i in first.items():
        timing[k] = sum(role == "agent" for role, _ in h[:i]) + 1
    return c, phases, timing


def divergence(left, right, annotations, other):
    """实际公开消息的首次分歧，不把仅有内部状态差异当作处理效应。"""
    x, y = left["hist"], right["hist"]
    i = next((j for j, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
    if i == len(x) == len(y):
        return "identical"

    def stage(h, marks):
        if i == len(h):
            return "end"
        role, a = h[i]
        if role != "agent":
            return "external"
        if i in marks:
            return marks[i]
        if a == HOLD:
            return "hold"
        if a["name"] in WRITES:
            return "write"
        return "message" if a["name"] == "respond" else "tool"

    return stage(x, annotations) + "/" + stage(y, other)


FIELDS = ("n", "strict", "wrong_write", "ask", "answered", "item1", "item2", "across_rounds",
          "domain", "domain_item1", "domain_item2", "domain_joint", "domain_to_pool",
          "domain_to_disclosure", "domain_later", "gaps", "conflicts",
          "same_round", "basket", "payment", "basket_payment", "exact", "first_exact_after_ask",
          "disclosed", "approved", "first_exact_stop", "revision_cue", "renew", "renew_approved",
          "renew_strict", "withdrawal", "after_block",
          "after_withdrawal", "after_stop", "expired_dispatch")


def augment(rows, arms, final, labels, stats):
    main, target = list(stats["arms"]), stats["target"]
    require(len(rows) == len(final) == len(labels) == stats["n"] and target == arms[-1])
    by, strata = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter))
    forks = defaultdict(lambda: defaultdict(Counter))
    times = defaultdict(lambda: defaultdict(Counter))
    replacement = defaultdict(list)
    for r, task, label in zip(rows, final, labels):
        ref, results, marks = choice_audit.reference(task), {}, {}
        model = choice_audit.verify_assignment(r["arms"][target], label)
        tags = choice_audit.layers(label, model)
        for a in main:
            c, marks[a], timing = inspect(r["arms"][a], ref, a != "plain")
            for event in r["arms"][a]["trace"]:
                if event["kind"]=="draft49":
                    i=event["index"]
                    require(event["radius"]>=0 and 1<=event["width"]<=128)
                    c["draft_selected"]=1
                    if marks[a].get(i)=="ask":
                        c["draft_sent"]=1
                        c["draft_strict"]=c["strict"]
                        c["draft_disclosed"]=c["disclosed"]
                        c["draft_width_sum"]+=event["width"]
                        c["draft_radius_sum"]+=event["radius"]
                if event["kind"]=="scope_check48":
                    c["scope_check"]=1
                if event["kind"]=="partition48":
                    require(0 < event["asked"] <= event["total"] and
                            1 <= event["complete"] <= event["worst"])
                    c["partition"]=1
                    c["partition_count"]+=1
                    c["asked_fields"]+=event["asked"]
                    c["all_fields"]+=event["total"]
                    if event["asked"] < event["total"]:
                        c["compressed"]=1
                        c["compressed_strict"]=c["strict"]
            by[a].update(c)
            results[a] = c
            if "new_item_ids" in ref["kwargs"]:
                replacement[a].append(c["strict"])
            for k, step in timing.items():
                times[a][k][step] += 1
            for tag in tags:
                if tag.startswith(("op/", "model/", "budget/", "revision/", "partial/")):
                    strata[tag][a].update({k: c[k] for k in FIELDS if c[k] or k in ("n", "strict")})
        for a in main:
            if a == target:
                continue
            d = divergence(r["arms"][target], r["arms"][a], marks[target], marks[a])
            delta = results[target]["strict"] - results[a]["strict"]
            forks[a][d]["win" if delta > 0 else "loss" if delta < 0 else "tie"] += 1
    for a, c in by.items():
        orig = stats["arms"][a]
        for k, other in (("n", "n"), ("strict", "strict"), ("wrong_write", "extra_effects_users"),
                         ("exact", "pool_exact_users"), ("disclosed", "exact_disclosed_users"),
                         ("approved", "exact_valid_users")):
            if a != "plain" or k in ("n", "strict", "wrong_write"):
                require(c[k] == orig[other])
        if a != target:
            require([sum(f[k] for f in forks[a].values()) for k in ("win", "tie", "loss")]
                    == list(stats["pairs"][a]["strict"]["wtl"]))
    subset = {}
    n = len(replacement[target])
    if n:
        w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=5000) / n
        subset = {a: differences(replacement[target], replacement[a], w) for a in main if a != target}
        if n == len(rows):
            for a, paired in subset.items():
                require(paired["wtl"] == stats["pairs"][a]["strict"]["wtl"])
    return dict(lattice=dict(arms=by, strata=strata, first_step=times, divergence=forks,
                             replacement_n=n, replacement_pairs=subset))


def collect(name):
    return choice_audit.collect(name, extra=augment)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name", choices=["lattice47", "field48", "closure49"])
    print(json.dumps(collect(parser.parse_args().name), sort_keys=True, allow_nan=False,
                     separators=(",", ":")))
