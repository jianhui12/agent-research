"""单独冻结的改口面板。第一版动作只供诊断，最终动作才计分。"""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from .op_sample import group
from .pre_panel import _source, _tasks, _offer, _tell, STATUS, TOOLS
from .tau_tasks import seed

SEED = 11412
KINDS = ("modify", "exchange", "ret", "cancel")


def _distance(a, b):
    return sum(a[k] != b[k] for k in a)


def _pair(data, order, kind):
    size = {"cancel":0, "ret":2, "modify":1, "exchange":1}[kind]
    offer = _offer(data, order, kind, size, SEED)
    if not offer:
        return
    kw, selected = offer
    user = data["users"][order["user_id"]]
    if kind == "cancel":
        first, last = "ordered by mistake", "no longer needed"
        if seed(SEED, "reason", kw["order_id"]) % 2:
            first, last = last, first
        before, after = dict(kw, reason=first), dict(kw, reason=last)
        correction = ("you no longer need the order" if last == "no longer needed"
                      else "you placed the order by mistake")
        revision = f"correct your reason for cancelling. The actual reason is that {correction}."
        shown, distance = [], 0
    elif kind == "ret":
        before = dict(kw, item_ids=kw["item_ids"][:1])
        after = kw
        revision = (f"add the {selected[1][0]['name']} to the same return. "
                    "You now want to return both items together.")
        shown, distance = selected[:1], 0
    else:
        old = selected[0][0]
        variants = data["products"][old["product_id"]]["variants"]
        method = user["payment_methods"][kw["payment_method_id"]]
        eligible = [v for key, v in variants.items() if key == v["item_id"] and v["available"]
                    and key != old["item_id"] and v["options"] != old["options"]
                    and v["options"].keys() == old["options"].keys()
                    and sum(z["options"] == v["options"] for z in variants.values()) == 1
                    and (method["source"] != "gift_card" or
                         method["balance"] >= v["price"] - old["price"])]
        if len(eligible) < 2:
            return
        def rank(pair):
            a, b = pair
            return (_distance(a["options"], b["options"]),
                    seed(SEED, "pair", a["item_id"], b["item_id"]), a["item_id"], b["item_id"])
        first, last = min(permutations(eligible, 2), key=rank)
        distance = _distance(first["options"], last["options"])
        before, after = (dict(kw, new_item_ids=[v["item_id"]]) for v in (first, last))
        shown = [(old, first)]
        changes = ", ".join(f"{k}: {v}" for k,v in sorted(last["options"].items())
                            if first["options"][k] != v)
        revision = (f"change your mind about the {old['name']}. You now want {changes}. "
                    "Keep the other features you requested.")
    instruction = (_tell(user, kind, before, shown)
                   + " Start with that request. Only when the agent first asks you to approve "
                   + "the proposed transaction, " + revision)
    return distance, before, after, instruction


def _select(data, excluded):
    used = set(excluded)
    emails = Counter(x["email"].casefold() for x in data["users"].values())
    out = []
    for kind in KINDS:
        candidates = []
        for oid, order in data["orders"].items():
            uid = order["user_id"]
            if uid in used or emails[data["users"][uid]["email"].casefold()] != 1:
                continue
            pair = _pair(data, order, kind)
            if pair:
                candidates.append((pair[0], seed(SEED, kind, oid), oid, uid, pair))
        n = 0
        for _, _, _, uid, pair in sorted(candidates):
            if uid not in used:
                used.add(uid)
                out.append((uid, kind, *pair))
                n += 1
                if n == 3:
                    break
        if n != 3:
            raise ValueError(f"not enough eligible accounts for {kind}")
    return sorted(out, key=lambda r: (seed(SEED, "position", r[0]), r[0]))


@lru_cache(maxsize=2)
def _panel(root):
    data, old = _source(root)
    blocked = old.union(t.user_id for t in _tasks(root, 0))
    from tau_bench.envs.retail.tools import ALL_TOOLS
    from tau_bench.types import Action, Task
    tools = {tool.get_info()["function"]["name"]: tool for tool in ALL_TOOLS}
    first, final = [], []
    changes = Counter()
    selected = _select(data, blocked)
    if len(selected) != 12 or len({group(r[0]) for r in selected} - {group(u) for u in blocked}) != 12:
        raise ValueError("revision account overlap")
    for uid, kind, distance, before, after, instruction in selected:
        outcomes = []
        if kind in ("modify", "exchange"):
            changes[distance] += 1
        for kw, target in ((before, first), (after, final)):
            a = Action(name=TOOLS[kind], kwargs=kw)
            trial = deepcopy(data)
            receipt = tools[a.name].invoke(data=trial, **deepcopy(a.kwargs))
            outcome = trial["orders"][kw["order_id"]]
            if str(receipt).startswith("Error") or trial == data or outcome["status"] != STATUS[kind]:
                raise ValueError("invalid revision reference")
            outcomes.append(outcome)
            target.append(Task(user_id=uid, actions=[a], instruction=instruction, outputs=[]))
        if outcomes[0] == outcomes[1]:
            raise ValueError("indistinguishable revision")
    digest = sha256(json.dumps(selected, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    summary = dict(seed=SEED, n=len(final), sha256=digest, overlap=sum(t.user_id in blocked for t in final),
                   available_before_selection=len(set(data["users"]) - blocked),
                   strata=Counter(f"{a.name}/{len(a.kwargs.get('item_ids', []))}"
                                  for t in final for a in t.actions), changed_fields=changes)
    return first, final, summary


def tasks(root):
    return deepcopy(_panel(Path(root).resolve())[1])


def initial(root):
    return deepcopy(_panel(Path(root).resolve())[0])


def rows(root):
    return [dict(domain="retail", split="rev41", index=i, id=f"retail/rev41/{i}",
                 group=group(t.user_id)) for i,t in enumerate(tasks(root))]


def summary(root):
    return deepcopy(_panel(Path(root).resolve())[2])


if __name__ == "__main__":
    print(json.dumps(summary(Path("results/external_tau_59a200c")), sort_keys=True))
