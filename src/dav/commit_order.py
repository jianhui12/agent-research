"""同风险计划的顺序比较。只用于给定假设下的数学核验，不修改正式决策。"""


def interchange(probe, offer, renewal):
    """给定仍有错配且此前未获批，返回先 P 相对先 A 的成功增量、减少的错误批准。"""
    lp, dp = probe
    la, da = offer
    if min(lp, dp, la, da, renewal) < 0 or max(lp+dp, la+da, renewal) > 1:
        raise ValueError("invalid branch masses")
    return renewal*(dp*la-da*lp), (1-la-da)*(lp+dp)


def late(word):
    """在复核优先的交换条件成立时，将所有可右移的非末尾审批右移。"""
    if set(word)-{"A", "P"} or "AA" in word:
        raise ValueError("illegal plan")
    end = int(word.endswith("A"))
    k = word.count("A")-end
    return "P"*(word.count("P")-k)+"AP"*k+"A"*end
