"""只读、逐行复核已结束的零售训练集批次。标签只在此处与日志连接。

python -B -m dav.suffix_audit txH tx29 sf30 --arms v29
旧日志仅保留审核事件和已发动作。candidate_log=1 另存解析、绑定后的
draft/alt 和进入授权门的 plan，均按当时的历史长度 index 定位。
只统计已观察的行为，不推断未选分支、自然语言授权或可挽救的反事实。
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from .op_policy import admissible, approval, assent, describe
from .op_sample import group
from .tau_tasks import PIN, WRITES
from .tx_policy import key, linked_yes


FORMAL = ("I have not submitted this request yet. Please check the full list: ",
          "Nothing has been changed. Please check all the items and details: ")
FIELDS = {"order_id", "item_ids", "new_item_ids", "payment_method_id", "reason",
          "user_id", "address1", "address2", "city", "state", "country", "zip"}


def require(condition):
    if not condition:
        raise ValueError("批次不完整、版本不符或日志与清单不一致")


def rendering(h, msg, ref):
    """旧格式只能判断披露等价。按文本字段次序重排，再完整比对模板。"""
    if msg.startswith(FORMAL[0]):
        def position(k):
            return msg.find(", " + k.replace("_", " ") + " ")
        kw = ref["kwargs"]
        ordered = {k: kw[k] for k in sorted(kw, key=position)}
        return msg == describe(h, dict(ref, kwargs=ordered))
    prefix = FORMAL[1] + ref["name"].replace("_", " ") + " "
    suffix = ". Do you authorize this transaction? Please reply yes or specify changes."
    if msg.startswith(prefix) and msg.endswith(suffix):
        try:
            return key(json.loads(msg[len(prefix):-len(suffix)])) == key(ref["kwargs"])
        except ValueError:
            return False
    return False


def observations(e):
    h = [tuple(x) for x in e["hist"]]
    candidates, tickets, attempts = [], [], []
    for t in e.get("trace", []):
        if t["kind"] == "candidate":
            require(t["source"] in {"draft", "alt", "plan"} and 0 < t["index"] <= len(h))
            if t["action"]["name"] in WRITES:
                candidates.append((t["index"], t["source"], t["action"]))
    ev = e.get("event")
    if ev:
        for field in ("draft", "alt", "chosen"):
            a = ev.get(field)
            if a and a["name"] in WRITES:
                candidates.append((ev["index"], field, a))
    for i, (role, a) in enumerate(h):
        if role != "agent":
            continue
        kind, result = h[i+1] if i+1 < len(h) else (None, None)
        if a["name"] in WRITES:
            candidates.append((i, "attempt", a))
            state = ("unobserved" if kind != "tool" else
                     "tool_error" if result.lower().startswith("error") else "accepted")
            attempts.append((i, key(a), state))
        if a["name"] == "respond" and a["kwargs"]["content"].startswith(FORMAL):
            tickets.append((i, a["kwargs"]["content"], result if kind == "customer" else None))
    require(len(attempts) == e["writes"])
    return h, candidates, tickets, attempts


def reply_state(h, i, answer, ref, reason):
    # STOP 优先于肯定词。末次非终止回复后已无下一步才计预算截断。
    if answer is None:
        return "no_reply"
    if "###STOP###" in answer:
        return "confirm_stop"
    prefix = h[:i+2]
    if not admissible(prefix, ref):
        return "gate_block"
    if not (approval(answer) or assent(answer) or linked_yes(prefix, (i, h[i][1], ref))):
        return "assent_unrecognized"
    if len(h) == i+2 and reason in ("timeout", "steps"):
        return "assent_" + reason
    return "assent_no_write"


def missing(ref, obs, reason, complete, counts):
    """每个未命中效果仅获一个阶段标签。独立记录来源和最接近的错绑字段。"""
    h, candidates, tickets, attempts = obs
    token = key(ref)
    same = [(i, source) for i, source, a in candidates if key(a) == token]
    for source in {s for _, s in same}:
        counts["source"][source] += 1
    if same:
        counts["source"]["any_structured"] += 1
    # 先看实际尝试，再看同一轮的正式披露，最后才看未执行的草案。
    for _, k, state in reversed(attempts):
        if k == token:
            return state
    for i, msg, answer in reversed(tickets):
        plans = [a for j, s, a in candidates if j == i and s == "plan"]
        if plans and not any(key(x) == token for x in plans):
            continue
        if rendering(h[:i], msg, ref):
            state = reply_state(h, i, answer, ref, reason)
            return state if plans else "text_" + state
    if same:
        for i, src in reversed(same):
            if src == "plan" and not admissible(h[:i], ref):
                return "gate_block"
        return "candidate_no_matching_ticket"
    # 未复核的旧草案不可见。缺失只能称为未见。近似字段不用于计算命中。
    kw = ref["kwargs"]
    diffs = []
    for _, _, a in candidates:
        if a["name"] == ref["name"]:
            b = a["kwargs"]
            diffs.append({f for f in kw.keys() | b.keys()
                          if f not in kw or f not in b or key(kw[f]) != key(b[f])})
    if diffs:
        nearest = min(diffs, key=lambda d: ("order_id" in d, len(d)))
        counts["mismatch"].update({k if k in FIELDS else "other" for k in nearest})
        counts["unseen"]["same_tool_other_fields"] += 1
    else:
        counts["unseen"]["other_tool" if candidates else "no_structured_write"] += 1
    return "no_exact_logged" if complete else "unknown_legacy"


def diagnose(e, refs, complete=False):
    """每题一个分层。effects 和 missing_tool 按参考多重集计，tasks 按用户计。"""
    obs = observations(e)
    h, candidates, tickets, attempts = obs
    target = Counter(map(key, refs))
    seen = Counter(k for _, k, state in attempts if state == "accepted")
    remaining = target - seen
    hit = sum((target & seen).values())
    c = defaultdict(Counter)
    # 同一前缀的 draft、alt 和 plan 可能是同一个载荷。跨轮并集只表示覆盖，
    # 不能保证它们能共存、已经获准或有足够时间逐一执行。
    positions = {(i, key(a)) for i, _, a in candidates if key(a) in target}
    available = Counter(k for i, k in positions)
    eligible = Counter(k for i, k in positions if admissible(h[:i], json.loads(k)))
    c["tasks"].update(n=1, ok=e["y"], no_write=int(not attempts),
                      partial=int(0 < hit < len(refs)), hit_all=int(bool(refs) and hit == len(refs)),
                      all_structured=int(bool(refs) and target <= available),
                      all_admissible=int(bool(refs) and target <= eligible),
                      stop_without_formal=int(not tickets and e["reason"] == "stop"),
                      structured_write_seen=int(bool(candidates)))
    c["terminal"][e["reason"]] += 1
    c["effects"].update(reference=len(refs), matched=hit, missing=len(refs)-hit,
                        extra=sum((seen-target).values()))
    for _, _, ans in tickets:
        c["formal"]["sent"] += 1
        if ans and "###STOP###" in ans:
            c["formal"]["stop"] += 1
            c["formal"]["yes_stop"] += int(ans.lower().strip().startswith("yes"))
    first = next((i for i, k, s in attempts if k in target and s == "accepted"), None)
    for token, n in remaining.items():
        ref = json.loads(token)
        c["missing_tool"][ref["name"]] += n
        # 重复参考载荷不能把同一份许可或同一条草案分给多个操作。
        stage = ("duplicate_unresolved" if target[token] > 1 else
                 missing(ref, obs, e["reason"], complete, c))
        c["stage"][stage] += n
        if first is not None:
            positions = [i for i, _, a in candidates if key(a) == token]
            when = ("after" if any(i > first for i in positions) else
                    "before_only" if positions else "unseen")
            c["partial_relative_to_first_hit"][when] += n
    return c


def report(path, catalog, arms=None):
    m = json.loads((path / "manifest.json").read_text())
    summary = json.loads((path / "summary.json").read_text())
    require(m["source"] == PIN and m["done"] == m["total"] == summary["n"] == len(m["tasks"]))
    require(m["done"] > 0 and (path / "errors.jsonl").stat().st_size == 0)
    selected = arms or m["arms"]
    require(set(selected) <= set(m["arms"]) and len(selected) == len(set(selected)))
    complete = m.get("candidate_log") == 1
    total = {a: defaultdict(lambda: defaultdict(Counter)) for a in selected}
    digest, users = sha256(), set()
    with (path / "panel.jsonl").open("rb") as panel:
        for task in m["tasks"]:
            raw = panel.readline()
            digest.update(raw)
            row = json.loads(raw)
            require(all(row[k] == v for k, v in task.items()) and set(row["arms"]) == set(m["arms"]))
            require(row["domain"] == "retail" and row["split"] == "train")
            require(0 <= row["index"] < len(catalog))
            t = catalog[row["index"]]
            require(group(t.user_id) == row["group"] and row["group"] not in users)
            users.add(row["group"])
            refs = [dict(name=a.name, kwargs=a.kwargs) for a in t.actions if a.name in WRITES]
            for arm in selected:
                e = row["arms"][arm]
                require(e["y"] in (0, 1) and e["reason"] in ("stop", "transfer", "steps", "timeout"))
                require(not e["y"] or e["s"] <= m["deadline"])
                counts = diagnose(e, refs, complete)
                strata = ["multi" if len(refs) > 1 else "single" if refs else "none"]
                if len(refs) == 1 and not e["writes"]:
                    strata.append("single_no_write")
                for label in strata:
                    for metric, value in counts.items():
                        total[arm][label][metric].update(value)
        require(not panel.readline())
    for arm in selected:
        require(sum(v["tasks"]["ok"] for k, v in total[arm].items()
                    if k != "single_no_write") == summary["arms"][arm]["ok"])
    return dict(n=m["done"], sha256=digest.hexdigest(), commit=m["commit"],
                candidate_log=int(complete), arms=total)


def main():
    from .live_env import load
    parser = ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--root", type=Path, default=Path("results/external_tau_59a200c"))
    args = parser.parse_args()
    require(all(re.fullmatch(r"[A-Za-z0-9_-]+", r) for r in args.runs))
    catalog = load(args.root)["retail/train"]
    data = {r: report(Path("results/dav_live_" + r), catalog, args.arms) for r in args.runs}
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
