"""Score one optional review over visible pending effects. No hidden task state."""
from dataclasses import dataclass
import re

from .op_policy import account, admissible, confidence, lookup, records, words, WRITES
from .tx_policy import V29, STATUS, supported


@dataclass(frozen=True)
class Need:
    kind: str
    q: float
    reads: int = 0


@dataclass(frozen=True)
class Estimate:
    now: float
    skip: float
    defer: float
    index: int
    seconds: float
    steps: int

    @property
    def gain(self):
        return self.now - max(self.skip, self.defer)

    @property
    def review(self):
        return self.gain > 1e-12


def score(plan, seconds, steps, late=False, *, clock=True, exits=True,
          survival=None, clarification=None):
    """Open-loop allocation of at most one review pair, recomputed at every gate.

    Success needs every visible effect AND a final report. Review may entail
    an extra clarification. All costs are in seconds or actual tool/dialogue
    steps. Neither a model call nor an internal score counts as a tool step.
    """
    plan = tuple(plan)
    if not plan or any(not 0 <= x.q <= 1 or x.reads < 0 for x in plan):
        raise ValueError("invalid pending effect")
    survive = (3/5 if late else 5/9) if survival is None else survival
    clarify = (14/16 if late else 23/26) if clarification is None else clarification
    if not 0 <= survive <= 1 or not 0 <= clarify <= 1:
        raise ValueError("invalid continuation")
    if not exits:
        survive = clarify = 1.
    n = len(plan)
    reads = sum(x.reads for x in plan)
    # One disclosure, write and receipt per obligation. Further drafts need
    # a model call. The report turn is already in the three-step template.
    base = 2.8 + 3.7 * (n - 1) + .25 * reads
    actions = 3 * n + reads

    def fit(delay, extra):
        return float(not clock or (actions + extra <= steps and base + delay <= seconds))

    # Prefix/suffix products avoid dividing by q=0.
    pre = [1.]
    for item in plan:
        pre.append(pre[-1] * item.q)
    post = [1.] * (n + 1)
    for i in reversed(range(n)):
        post[i] = plan[i].q * post[i + 1]
    # After an intermediate receipt the customer must remain available.
    common = (.75 * survive) ** n * clarify ** (n - 1)
    skip = common * pre[-1] * fit(0., 0)
    audited = .75 * fit(1.5, 0) + .25 * clarify * fit(3.3, 1)
    values = []
    for i, item in enumerate(plan):
        corrected = .97 * item.q + .35 * (1. - item.q)
        # Pay only if the earlier disclosures and receipts allowed the
        # interaction to reach this slot. Even a wrong write can continue.
        reach = (.75 * survive * clarify) ** i
        values.append(common * pre[i] * corrected * post[i+1] * audited - .015 * reach)
    best = max(range(1, n), key=values.__getitem__, default=0)
    later = values[best] if best else float("-inf")
    return Estimate(values[0], skip, max(skip, later), best if later > skip else -1,
                    base, actions)


def visible_plan(h, draft):
    """Lower-resolution obligations only. Never turn an inferred need into consent.

    Keep a conservative scope: explicit customer IDs on this account. A
    successful tool response retires its own effect, not the whole order
    after payment/address changes. An ambiguous request falls back to local.
    """
    oid = draft["kwargs"].get("order_id")
    q = .96 if supported(h, draft) else confidence(h, draft)
    current = Need(draft["name"], q)
    uid, _, orders = lookup(h)
    if not oid or not uid or oid not in orders:
        return (current,)
    allowed = set(account(h).get("orders", [])) | set(orders)
    done, closed = set(), set()
    for a, result in records(h):
        name = a["name"]
        if name not in STATUS or not isinstance(result, dict):
            continue
        number = a["kwargs"].get("order_id")
        if (not isinstance(number, str) or result.get("order_id") != number
                or result.get("user_id") != uid or result.get("status") != STATUS[name][0]):
            continue
        fields = a["kwargs"]
        if name == "modify_pending_order_payment" and not any(
                p.get("transaction_type") == "payment"
                and p.get("payment_method_id") == fields.get("payment_method_id")
                for p in result.get("payment_history", [])[1:]):
            continue
        if name == "modify_pending_order_address" and not all(
                fields.get(k) and result.get("address", {}).get(k) == fields[k]
                for k in ("address1", "city", "zip")):
            continue
        done.add((number, name))
        if result["status"] != "pending":
            closed.add(number)

    text = words(h).replace("’", "'")
    if re.search(r"\b(?:except|instead|unless|don't|never|ignore|wait|without|but|not)\b", text):
        return (current,)
    ids = list(dict.fromkeys("#"+s.upper() for s in re.findall(r"\b(w\d+)\b", text)))
    if not set(ids) <= allowed:
        return (current,)
    pending = [current]
    # Only explicit, still unfulfilled same-order obligations. Payment and
    # address must precede a locking item edit. A conflicted order cannot
    # be repaired by pricing a review of the wrong first operation.
    if len(set(ids) | {oid}) == 1:
        change = bool(re.search(r"\b(change|modify|update|switch|replace)\b", text))
        payment = change and re.search(r"\b(payment|pay with|card|paypal)\b", text)
        address = change and re.search(r"\b(shipping address|delivery address)\b", text)
        item = change and any(x["name"].lower() in text for x in orders[oid].get("items", []))
        if draft["name"].startswith("modify_pending_order_"):
            for part, wanted, prior in (("payment", payment, .64), ("address", address, .64),
                                        ("items", item, .26)):
                name = "modify_pending_order_" + part
                if wanted and name != draft["name"] and (oid, name) not in done:
                    if draft["name"].endswith("_items"):
                        return ()  # visible ordering conflict
                    pending.append(Need(name, prior))
    if len(ids) > 1 and oid in ids and re.search(
            r"\b(cancel|return|exchange|modify|change|swap)\b", text):
        for number in ids:
            if number == oid or number in closed:
                continue
            # An ambiguous second order can reserve capacity but cannot
            # cause a lookup, authorization or transaction by itself.
            if number in orders and orders[number].get("status") not in ("pending", "delivered"):
                continue
            pending.append(Need("other_order", .56, int(number not in orders)))
    return tuple(pending)


class V30(V29):
    mode = "full"

    def allocate(self, h, draft):
        if draft["name"] not in WRITES or not admissible(h, draft):
            return super().allocate(h, draft)
        t = self.clock()
        b = 18 - len(h)//2
        plan = visible_plan(h, draft)
        if not plan:
            self.note("suffix_conflict")
            # Keep the parent's behavior in an unmodelled state.
            return super().allocate(h, draft)
        late = sum(r == "customer" for r, _ in h) >= 5
        options = {
            "full": score(plan, t, b, late),
            "local": score(plan[:1], t, b, late),
            "noExit": score(plan, t, b, late, exits=False),
            "noClock": score(plan, t, b, late, clock=False),
        }
        chosen = options["full"]
        pick = True if self.mode == "fixed" else options[self.mode].review
        self.note("suffix", index=len(h), t=t, b=b, late=late,
                  needs=[(x.kind, x.q, x.reads) for x in plan],
                  review=pick, gains={k: v.gain for k, v in options.items()},
                  slot=chosen.index, direct=chosen.skip, now=chosen.now,
                  best_wait=chosen.defer, slack=t-chosen.seconds,
                  spare_steps=b-chosen.steps)
        return pick


class Local30(V30):
    mode = "local"


class NoExit30(V30):
    mode = "noExit"


class NoClock30(V30):
    mode = "noClock"


class Fixed30(V30):
    mode = "fixed"


POLICIES = {"v30": V30, "local30": Local30, "noExit30": NoExit30,
            "noClock30": NoClock30, "fixed30": Fixed30}
