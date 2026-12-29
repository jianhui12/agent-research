"""联合求解与确认策略可独立禁用。所有写入仍由 Link 严格验证。"""
import re

from .intent_scope import ticket
from .link_follow import Follow
from .link_bundle import FORGOT
from .open_space import CANCEL, RETURN, CHANGE, EXCHANGE, build_space
from .op_policy import WRITES, say

CONFIG = {"v41": (True, True), "freeze41": (True, True),
          "joint41": (True, False), "confirm41": (False, True)}

# 只放宽独立礼貌从句和明确表示遗漏的元数据，实际条件保留在原句中。
COURTESY = re.compile(
    r"\bif (?:possible|that's (?:ok(?:ay)?|alright)|that is (?:ok(?:ay)?|alright))"
    r"(?=\s*(?:[.!?]|$))|\b(?:i (?:was|am) wondering|i'm wondering) if "
    r"(?=i (?:could|can) (?:cancel|return)\b)")
FORGOT_ITEMS = re.compile(
    r"\bi (?:don't (?:remember|recall)|am not sure about|'m not sure about) "
    r"(?:the )?(?:specific )?items(?=\s*(?:[.!?,]|$))")
NOT_NEEDED = re.compile(
    r"\bi (?:don't|do not) (?:need|want) (?:it|them|the order|this order) (?:anymore|any more)\b")


def recovery(h, prior, oid, space):
    """在匹配视图处理礼貌语。签发、授权验证始终用原始对话。"""
    if prior or space.get("blocked") or space["read"] or space["choices"] or not oid:
        return space
    view = []
    for role, s in h:
        if role == "customer":
            s = " ".join(s.lower().replace("’", "'").split())
            s = COURTESY.sub(" ", s)
            s = FORGOT_ITEMS.sub(" ", s.replace("i'm not sure about the specific items",
                                                 "i am not sure about the specific items"))
            s = NOT_NEEDED.sub("i no longer need it", s)
        view.append((role, s))
    z = build_space(view, None, resolved=oid, metadata=FORGOT)
    if z["operation"] not in (CANCEL, RETURN) or z["oid"] != oid or z["read"]:
        return space
    if space["operation"] not in (None, z["operation"]):
        return space
    if any(not ticket(h, a) for a in z["choices"]):
        return space
    return z


def choose(h, a, remaining, revising):
    """风险信号来自可见前缀，禁止读取客户任务、模型或参考标识。"""
    turns = [s for role, s in h if role == "customer"]
    near = (remaining < 6 or 18-len(h)//2 <= 4 or len(turns) >= 4 or
            bool(re.search(r"\b(?:thanks|thank you|that's all|in a hurry|quickly)\b",
                           turns[-1], re.I)))
    if revising:
        return "revised"
    # 即将结束时压缩说明，保留全部交易字段和结果核对。非紧迫时明确下一步。
    if near:
        return "pending"
    return "verify"


class Pre(Follow):
    def __init__(self, arm, *args):
        super().__init__("freeze40" if arm == "freeze41" else "v40", *args)
        self.joint, self.active = CONFIG[arm]
        self.request = None

    def plan(self, h, prior):
        s = super().plan(h, prior)
        self.request = None
        if not self.joint or not self.oid or s.get("blocked"):
            return s
        from .pre_joint import improve
        before = s
        if s["operation"] in (CHANGE, EXCHANGE):
            s = improve(h, prior, self.oid, s)
        else:
            s = recovery(h, prior, self.oid, s)
        if s != before:
            self.note("joint_update", index=len(h), before=before["missing"], after=s["missing"])
        self.focus = False if s.get("blocked") else s.get("focus")
        if s.get("prompt") and not s.get("blocked"):
            self.request = (s["missing"], s["prompt"])
        return s

    def clarify(self, h, left, field, choices):
        if not self.request or field != self.request[0] or self.focus is False:
            return super().clarify(h, left, field, choices)
        mark = "joint:"+self.request[1]
        if mark in self.asked or len(self.asked)>=3 or left()<4 or 18-len(h)//2<4:
            return None
        self.waiting = len(h)
        self.asked.add(mark)
        if self.anchor is None and choices:
            self.anchor = choices
        self.note("open_ask", index=len(h), field=field)
        return say(self.request[1])

    def fallback(self, h, left, space):
        if self.joint and (space.get("blocked") or space.get("missing")):
            return self.pause()
        return super().fallback(h, left, space)

    def finalize(self, h, left, a):
        if self.active and a["name"] in WRITES:
            self.form = choose(h, a, left(), self.expired is not None)
            self.note("confirm_mode", index=len(h), mode=self.form)
        return super().finalize(h, left, a)


def make(arm, *args):
    if arm not in CONFIG:
        raise ValueError(arm)
    return Pre(arm, *args)
