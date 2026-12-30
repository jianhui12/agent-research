"""逐个披露隐藏修订的有限模型。避免向策略暴露本次抽中的模型或队列。"""
from functools import lru_cache

MODELS = ("base", "flip", "quiet")
REGIMES = MODELS + ("blend", "drift", "fault")
BUDGETS = (5, 7, 9)
LIMIT = .10
LOW = (.86, .095, .035, .010)
HIGH = (.42, .33, .17, .08)


@lru_cache(None)
def prior(model, band):
    if isinstance(model, tuple):
        origin, theta = model
        if origin not in (*MODELS, "drift") or not 0 <= theta <= 1:
            raise ValueError("invalid uncertainty family")
        return prior(origin, band)
    if model not in REGIMES or band not in (0, 1):
        raise ValueError("unknown model or public band")
    if model == "blend":
        return tuple((x+y)/2 for x, y in zip(prior("base", band), prior("flip", band)))
    if model in ("quiet", "fault"):
        dist, silent = (.55, .27, .125, .055), .50
    elif model == "drift":
        dist, silent = (.24, .29, .285, .185), .74
    else:
        dist = (LOW, HIGH)[band ^ int(model == "flip")]
        silent = .08
    return tuple(x*m for x in dist for m in (1-silent, silent))


@lru_cache(None)
def kernel(model, action, k, mute):
    """给定当前队列和类型，事件的无条件概率。返回的表只读使用。"""
    if isinstance(model, tuple):
        origin, theta = model
        if origin not in (*MODELS, "drift") or not 0 <= theta <= 1:
            raise ValueError("invalid uncertainty family")
        nominal = kernel(origin, action, k, mute)
        if action != "V" or not k or theta == 0:
            return nominal
        q = nominal["quit"]
        change, clear = .93-.47*theta, .012+.438*theta
        return {"quit": q, "change": (1-q)*change, "clear": (1-q)*clear,
                "unsure": (1-q)*(1-change-clear)}
    if model not in REGIMES or k not in range(4) or mute not in (0, 1):
        raise ValueError("invalid latent state")
    active = k > 0
    if action in ("P", "A"):
        q, rate, event = (.04, .84, "same") if action == "P" else (.035, .42, "yes")
        if model == "drift":
            q *= 2
        reveal = rate if active and not mute else 0.
        return {"quit": q, "change": (1-q)*reveal, event: (1-q)*(1-reveal)}
    if action != "V":
        raise ValueError("unknown action")
    q = .215 if model in ("base", "flip", "blend") else .045
    if model == "drift":
        q = .15
    if not active:
        change, clear = 0., .94
    elif model == "fault":
        change, clear = .46, .45
    else:
        change, clear = .93, .012
    return {"quit": q, "change": (1-q)*change, "clear": (1-q)*clear,
            "unsure": (1-q)*(1-change-clear)}


def advance(mass, model, action, response):
    """前向滤波。保留证据质量，禁止分别归一化后丢掉各模型到达权重。"""
    row = [0.]*8
    for i, p in enumerate(mass):
        if p:
            event = kernel(model, action, i//2, i % 2)
            if response not in event or response == "quit":
                raise ValueError("not a continuing event")
            if event[response]:
                row[i-2*int(response == "change")] += p*event[response]
    return tuple(row)


def mismatch(mass):
    total = sum(mass)
    return sum(mass[2:])/total if total else None
