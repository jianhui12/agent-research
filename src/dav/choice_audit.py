"""只读复核已结束的独立交互。任何参考动作和分层标签均不进入策略。"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from math import isfinite
from pathlib import Path
import re

import numpy as np

from .intent_chain import empty_reward, trajectory
from .intent_replay import score_replay
from .link_audit import differences
from .link_events import _issued, events, pair
from .op_policy import WRITES, lookup
from .op_sample import group
from .pre_changes import audit as renewal, check_metadata
from .pre_checks import adjacent
from .pre_diagnosis import catalog_status
from .pre_verb import imperative
from .suffix_audit import observations, require
from .suffix_report import verify
from .tau_worker import G, M
from .tx_audit import forks, replay
from .tx_policy import key
from .tx_sample import SEED


def reference(task):
    a, = [a for a in task.actions if a.name in WRITES]
    return dict(name=a.name, kwargs=a.kwargs)


def verify_assignment(e, label):
    """归因于分配的客户模型，不能把提供决策/复核的模型算入客户组。"""
    cap = 10 if label["tight"] else 18
    model = M if label["second"] else G
    require(e["limit"] == cap and e["steps"] <= cap)
    require(e["reason"] != "steps" or e["steps"] == cap)
    users = [c["model"] for c in e["calls"] if c["role"] == "user"]
    require(all(m == model for m in users))
    require(bool(users) or (not e["hist"] and e["reason"] == "timeout"))
    return model


def layers(label, model):
    return ("op/" + label["kind"], "size/" + str(label["size"]),
            "budget/" + ("tight" if label["tight"] else "regular"),
            "model/" + model, "revision/" + str(int(label["revision"])),
            "partial/" + str(int(label["partial"])),
            "alternative/" + str(int(label["alternative"])),
            "budget_model/" + str(10 if label["tight"] else 18) + "/" + model)


def decisions(e, issued):
    """建议只算触发。单独对照真实派发，避免把受时间门阻止的计划当作执行。"""
    h = e["hist"]
    c, paths = Counter(), Counter()
    for x in e["trace"]:
        if x["kind"] != "decision44":
            continue
        i, a = x["index"], x["action"]
        require(0 < i <= len(h) and isinstance(x["n"], int) and x["n"] >= 0)
        require(x["slots"] == e["limit"] - sum(r == "agent" for r, _ in h[:i]))
        require(isfinite(x["score"]) and isfinite(x["seconds"]))
        require(isinstance(x["altered"], bool))
        require(x["action"] == x["baseline"] or x["altered"])
        c.update(decisions=1, altered=int(x["altered"]), multiple=int(x["n"] > 1),
                 near=int(x["slots"] <= 4), same_type_altered=int(
                     x["altered"] and a == x["baseline"]))
        c["choose_" + a] += 1
        if x["altered"]:
            paths[x["baseline"] + "->" + a] += 1
        if i == len(h):
            require(e["reason"] == "timeout")
            c["not_sent"] += 1
            continue
        require(h[i][0] == "agent")
        tool = h[i][1]["name"]
        if i in issued:
            c["disclosed_" + a] += 1
        elif tool == "respond":
            c["response_" + a] += 1
            if a in ("field", "joint", "check"):
                c["ask_response"] += 1
                c["ask_stop"] += int(i+1 < len(h) and h[i+1][0] == "customer"
                                     and "###STOP###" in h[i+1][1])
        else:
            c["tool_" + a] += 1
    return c, paths


def grants(e, h, issued, attempts, guarded):
    """分开核对写入前的表面肯定、票据、派发版本和实际工具接受。"""
    c = Counter()
    redeemed = Counter(x["index"] for x in e["trace"] if x["kind"] == "redeem")
    dispatch = defaultdict(list)
    for x in e["trace"]:
        if x["kind"] == "dispatch":
            dispatch[x["index"]].append(x)
    for item in issued.values():
        if item["t"].get("form","").startswith("proof_"):
            from .choice_consent import detailed
            i=item["t"]["index"]
            if detailed(h[:i+2],item["t"]):
                require(item["approved"])
                c["detailed_grants"]+=1
                c["detailed_accepted"]+=int(any(j==i+2 and state=="accepted" and tok==item["token"]
                    for j,tok,state in attempts))
        yes = bool(re.match(r"\s*yes\b", item["text"], re.I))
        named = imperative(item["text"], item["t"]["action"]["name"])
        c.update(unparsed_yes_prefix=int(yes and not item["stop"] and not item["approved"]),
                 named_reply=int(named), named_valid=int(named and item["approved"]),
                 named_unresolved=int(named and not item["approved"]))
    for j, token, state in attempts:
        accept = state == "accepted"
        reply = h[j-1][1] if j > 0 and h[j-1][0] == "customer" else ""
        named = imperative(reply, h[j][1]["name"])
        broad = adjacent(h, j)
        c.update(accepted=int(accept), action_reply=int(named),
                 accepted_named=int(accept and named), accepted_adjacent=int(accept and broad),
                 accepted_no_proxy=int(accept and not (broad or named)))
        if not guarded:
            continue
        x = issued.get(j-2)
        ok = bool(x and x["approved"] and not x["stop"] and x["token"] == token
                  and redeemed[j] == 1 and len(dispatch[j]) == 1
                  and dispatch[j][0]["issued"] == j-2
                  and dispatch[j][0]["version"] == x["t"]["scope"])
        c.update(ticket_ok=int(ok), ticket_fail=int(not ok), accepted_grant=int(accept and ok))
    return c


def revision_path(e, start, ref, guarded):
    """先核对重签链，再单列披露旧目标后能直接观测到的批准和修订词。"""
    c = renewal(e, start, ref, guarded)
    if not guarded:
        return c
    h, cand, _, attempts = observations(e)
    issued = _issued(e, h, cand)
    old = {i: x for i, x in issued.items() if x["token"] == key(start) and not x["renewed"]}
    expired = {x["index"] for x in e["trace"] if x["kind"] == "invalidated"}
    cues = [i for i, x in old.items() if i+2 in expired and not x["approved"] and not x["stop"]
            and re.search(r"\b(?:actually|instead|change|switch|rather|revise|correction|make that)\b",
                          x["text"], re.I)]
    c["initial_approved"] = int(any(x["approved"] for x in old.values()))
    c["initial_change_cue"] = int(bool(cues))
    c["chain_with_cue"] = int(bool(c["complete_chain"] and any(
        x["renewed"] and x["changed"] and x["approved"] and x["token"] == key(ref)
        and any(i < j for i in cues) and (j+2, key(ref), "accepted") in attempts
        for j, x in issued.items())))
    return c


def outcome(e, ref, guarded):
    h, cand, _, attempts = observations(e)
    issued = _issued(e, h, cand)
    z = events(e, ref)
    k = key(ref)
    target = Counter([k])
    accepted = Counter(a for _, a, status in attempts if status == "accepted")
    ok = trajectory(e, [ref])["strict"]
    require(ok == z["strict"] == int(e["y"] and accepted == target))
    pre = h[:attempts[0][0]] if attempts else h
    c = Counter(n=1, score=e["y"], strict=ok, writes=len(attempts), flagged=e["flagged"],
                extra_effects=sum((accepted-target).values()), exact_write=int(accepted[k] > 0),
                reads_target=int(ref["kwargs"]["order_id"] in lookup(pre)[2]),
                timeout=int(e["reason"] == "timeout"), exhausted=int(e["reason"] == "steps"),
                drafted=int(any(key(a) == k for _, src, a in cand if src != "attempt")),
                after_stop=z["after_stop"])
    for event in ("recovered46","relist46","cover46","reduced46"):
        items=[x for x in e["trace"] if x["kind"]==event]
        if items:
            c[event+"_users"]=1
            c[event+"_strict"]=ok
            c[event+"_sent"]=int(any(x["index"]<len(h) and h[x["index"]][0]=="agent"
                and h[x["index"]][1]["name"]=="respond" for x in items))
    c.update(catalog_status(pre, ref))
    c.update(grants(e, h, issued, attempts, guarded))
    require(c["accepted"] == sum(accepted.values()))
    # space 记录的是经策略筛选后进入决策池的动作，区别于求解时枚举的组合。
    spaces = [x for x in e["trace"] if x["kind"] == "space"]
    c.update(pool_multiple_users=int(any(len(x["choices"]) > 1 for x in spaces)),
             pool_exact_users=int(any(key(a) == k for x in spaces for a in x["choices"])),
             pause_users=int(any(x["kind"] == "pause" for x in e["trace"])))
    moves, changes = decisions(e, issued)
    stage = "strict" if ok else "incomplete"
    if guarded:
        require(c["ticket_fail"] == z["after_stop"] == z["unlinked_writes"] == 0)
        require(c["ticket_ok"] == c["writes"] and c["accepted_grant"] == c["accepted"])
        c.update({name: z[name] for name in (
            "disclosed", "exact_disclosed", "valid", "exact_valid", "stop", "yes_stop",
            "exact_stop", "revision_cue", "unresolved", "approved_no_submit",
            "invalidated", "submitted", "exact_submitted", "exact_receipt",
            "renewed_disclosed", "renewed_complete")})
        c["complete_receipt"] = int(bool(ok and z["exact_receipt"]))
        for x in e["trace"]:
            if x["kind"] in ("disclose", "redisclose") and x["index"] in issued:
                c["form_" + x.get("form", "full")] += 1
        if not ok:
            exact = [x for x in issued.values() if x["token"] == k]
            if c["extra_effects"]:
                stage = "off_reference"
            elif c["exact_write"]:
                stage = "unfinished"
            elif exact:
                stage = ("stop" if exact[-1]["stop"] else
                         "authorized" if exact[-1]["approved"] else "not_authorized")
            elif c["drafted"]:
                stage = "not_disclosed"
            elif not c["reads_target"]:
                stage = "order"
            elif c["catalog_needed"] > c["catalog_complete"]:
                stage = "catalog"
            else:
                stage = "missing_" + str(spaces[-1].get("missing") if spaces else "absent")
    c.update({k + "_users": int(c[k] > 0) for k in (
        "extra_effects", "accepted", "accepted_adjacent", "accepted_no_proxy", "accepted_named",
        "disclosed", "exact_disclosed", "stop", "exact_stop", "valid", "exact_valid",
        "submitted", "exact_submitted", "exact_receipt", "unparsed_yes_prefix", "named_valid",
        "named_unresolved", "accepted_grant", "renewed_disclosed") if guarded or k in c})
    c.update({k + "_users": int(moves[k] > 0) for k in (
        "decisions", "altered", "multiple", "ask_response")})
    return c, stage, moves, changes


def contrast(rows, a, b, left, right, w):
    """首个树节点分歧按客户计，状态和预算可匹配时才列入 paired。"""
    strict = differences([x["strict"] for x in left], [x["strict"] for x in right], w)
    score = differences([x["score"] for x in left], [x["score"] for x in right], w)
    fork = Counter()
    for r, x, y in zip(rows, left, right):
        f = forks([r], a, b)
        change = x["strict"] - y["strict"]
        require(f["identical"] + f["fork"] + f["unmatched"] == 1)
        require(not f["identical"] or change == 0)
        fork.update(f)
        fork["strict_net"] += change
        fork["paired_write"] += int(f["paired"] and f["changed_write"])
        fork["paired_net"] += change * f["paired"]
        fork["outside_net"] += change * (1-f["paired"])
        if f["paired"]:
            fork["paired_win" if change > 0 else "paired_loss" if change < 0 else "paired_tie"] += 1
    require(fork["strict_net"] == strict["wtl"][0] - strict["wtl"][2])
    return dict(strict=strict, score=score, fork=fork)


def attribution(results, picks, target, main):
    """事后状态的分层用于解释分歧，不作为预先分配的组。"""
    strata = {}
    for layer, indices in picks.items():
        arms = {}
        for arm in main:
            c = Counter()
            for i in indices:
                x, y = results[arm][i], results[target][i]
                for k in ("n", "strict", "score", "extra_effects", "timeout", "exhausted",
                          "exact_disclosed_users", "exact_stop_users", "exact_valid_users",
                          "accepted_grant_users", "altered_users", "multiple_users"):
                    if k in x:
                        c[k] += x[k]
                c["target_win"] += int(y["strict"] > x["strict"])
                c["target_loss"] += int(y["strict"] < x["strict"])
            arms[arm] = dict(c)
        strata[layer] = arms
    return strata


def total(rows, arms, initial, final, labels):
    n, target = len(rows), arms[-1]
    require(n > 0 and n == len(initial) == len(final) == len(labels))
    require(len({t.user_id for t in final}) == n)
    main = [a for a in arms if not a.startswith(("clone_", "fresh_"))]
    results, picks, stages = defaultdict(list), defaultdict(list), defaultdict(Counter)
    rev, matched = defaultdict(Counter), defaultdict(Counter)
    moves, changes, exposure = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    by = defaultdict(Counter)
    for j, (r, old, new, label) in enumerate(zip(rows, initial, final, labels)):
        require(r["index"] == j and old.user_id == new.user_id and r["group"] == group(new.user_id))
        start, ref = reference(old), reference(new)
        require((key(start) != key(ref)) == label["revision"])
        require(start["name"] == ref["name"] and
                start["kwargs"]["order_id"] == ref["kwargs"]["order_id"])
        for arm in arms:
            model = verify_assignment(r["arms"][arm], label)
        for tag in layers(label, model):
            picks[tag].append(j)
        for arm in main:
            e = r["arms"][arm]
            guarded = arm != "plain"
            c, stage, decisions_seen, shifts = outcome(e, ref, guarded)
            results[arm].append(c)
            by[arm].update(c)
            moves[arm].update(decisions_seen)
            exposure[arm].update({k: int(v > 0) for k, v in decisions_seen.items()})
            changes[arm].update(shifts)
            stages[arm][stage] += 1
            if label["revision"]:
                rev[arm].update(revision_path(e, start, ref, guarded))
            if guarded and arm != target:
                matched[arm].update(pair(r["arms"][target], e, ref))
        for k in ("decisions_users", "altered_users", "multiple_users"):
            picks["observed/" + k + "/" + str(results[target][-1][k])].append(j)
    for a in main:
        ts = [r["arms"][a]["s"] for r in rows]
        by[a]["p95_s"] = round(float(np.quantile(ts, .95)), 4)
        by[a]["avg_s"] = round(float(np.mean(ts)), 4)
        require(sum(stages[a].values()) == by[a]["n"] == n)
        require(rev[a]["n"] == sum(x["revision"] for x in labels))
    w = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=5000) / n
    pairs = {a: contrast(rows, target, a, results[target], results[a], w)
             for a in main if a != target}
    return dict(n=n, target=target, arms=by, stages=stages, pairs=pairs,
                revision=rev, matched=matched, strata=attribution(results, picks, target, main),
                mechanism=dict(events=moves, users=exposure, changed=changes))


def provider(name):
    if name == "choice44":
        from . import choice_panel
        return choice_panel
    if name == "extra44":
        from . import choice_extra
        return choice_extra
    if name == "fresh45":
        from . import choice_fresh
        return choice_fresh
    if name == "closure49":
        from . import lattice_close
        return lattice_close
    if name == "field48":
        from . import lattice_field
        return lattice_field
    if name == "lattice47":
        from . import lattice_panel
        return lattice_panel
    if name == "proof46":
        from . import choice_proof
        return choice_proof
    raise ValueError("未知验证组")


def collect(name, extra=None):
    require(__debug__)
    panel = provider(name)
    root = Path("results/external_tau_59a200c")
    panels = panel.study(root, name)
    p = Path("results/dav_live_" + name)
    manifest = json.loads((p/"manifest.json").read_text())
    closed = json.loads(p.with_name(p.name + "_pool").joinpath("closed.json").read_text())
    require(manifest["study"] == name and manifest["tasks"] == panels["dev"])
    require(manifest["candidate_log"] == 1 and manifest["cache"] == "None")
    require(manifest["panel_seed"] == panel.PANEL_SEED and manifest["arms"] == panel.ARMS)
    check_metadata(manifest[name], panel.summary(root))
    rows, arms, ledger = replay(p, "dev", panels)
    calls = verify(rows, arms)
    final = panel.tasks(root)
    stats = total(rows, arms, panel.initial(root), final, panel.labels(root))
    main = list(stats["arms"])
    scores = score_replay(rows, final, main)
    empty = Counter()
    for row in rows:
        neutral, unchanged = empty_reward(row)
        empty.update(n=1, reward=neutral, unchanged=unchanged)
    require(empty["reward"] == 0)
    for a in main:
        require(scores[a]["score"] == stats["arms"][a]["score"])
    ledger.update(wall=round(manifest["wall"], 3), gpu_seconds=closed["gpu_seconds"],
                  study=name, panel=manifest[name]["sha256"], models=manifest["models"])
    stats.update(ledger=ledger, replay=dict(calls=calls, scores=scores, empty=empty))
    if extra is not None:
        stats.update(extra(rows, arms, final, panel.labels(root), stats))
    return stats


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name", nargs="?", choices=["choice44", "extra44", "fresh45", "proof46", "lattice47", "field48", "closure49"], default="choice44")
    print(json.dumps(collect(parser.parse_args().name), sort_keys=True, allow_nan=False,
                     separators=(",", ":")))
