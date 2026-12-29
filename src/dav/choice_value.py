"""有限机会下的版本授权决策。估值只选择问什么、何时请求批准，不生成许可。"""
from collections import Counter, defaultdict
from functools import lru_cache
from math import isfinite


def partition(groups, members):
    children = defaultdict(list)
    for i in members:
        children[groups[i]].append(i)
    return [tuple(group) for group in children.values()]


def choose(n, queries, slots, seconds, *, ready=False, tentative=False, revise=False,
           pressure=False, uncertain=False, regime="v44", renew_weight=.72, contamination=.25):
    """对有限深度的回答分区求稳健继续价值。首步始终接受真实可行性约束。"""
    if (not 0 <= renew_weight <= 1 or not 0 <= contamination <= 1 or
            type(n) is not int or not 0 <= n <= 64 or type(slots) is not int or
            not isfinite(seconds) or (ready or tentative) and n != 1 or
            regime not in ("fixed44", "blind44", "freeze44", "v44")):
        raise ValueError("invalid decision state")
    if any(len(q["groups"]) != n or q["fields"] < 1 or q["kind"] not in
           ("field", "joint", "check") for q in queries):
        raise ValueError("invalid projected answer")
    can_offer = ready or tentative
    def cost(k):
        return max(Counter(queries[k]["groups"]).values(), default=0)
    # 一个动作槽用于请求批准，两个保留给提交和结果。绝不以收益越过硬门。
    candidates = tuple(range(len(queries))) if slots >= 4 and seconds >= 4 else ()
    enough = slots >= 3 and seconds >= 2.
    root = tuple(range(n))

    def solve(blind):
        if not enough:
            return ("pause", -1), 0., {("pause",-1):0.}
        horizon = 8 if blind else min(8, slots, 3 + int((seconds - 2.) // 1.2))
        horizon = max(horizon, 4 if candidates else 3)
        base = .27 if uncertain else .075
        if revise:
            base *= .55

        def close(b, risk, reissue, fast=False):
            # 初次确认后，修订分支还需完整地重新披露、批准、写入和回执。
            if b < 3:
                return 0.
            tight = (b <= 4 or pressure) and not blind
            survive = (.93 if tight else .955) if fast else (.79 if tight else .974)
            match = .82 if fast else .925
            recover = .0 if reissue or b < 4 else renew_weight * close(b-1, .06, True)
            # 许可可能针对过时的目标。此项保守扣减目标变化而未被说出的风险。
            return min(survive*((1-r)*match + r*recover - .18*r) - .009
                       for r in (risk*.65, min(.85, risk*1.25)))

        def finish(b, risk, reissue):
            scores = {("renew" if reissue else "offer", -1): close(b,risk,reissue)}
            if not reissue:
                scores["fast",-1] = close(b,risk,False,True)
            return scores

        @lru_cache(None)
        def future(members, available, b, depth):
            if b < 3:
                return 0.
            if len(members) == 1:
                return max(finish(b,.07,revise).values())
            if b < 4 or depth == 0:
                return 0.
            return max([0.] + [question(i,members,available,b,depth) for i in available
                        if len(partition(queries[i]["groups"],members)) > 1])

        def question(i, members, available, b, depth):
            q = queries[i]
            broad = q["kind"] == "joint"
            if b < 4:
                return 0.
            survival = .80 if ((b <= 4 or pressure) and not blind) else .966
            fidelity = max(.53, .96 - .058*min(q["fields"]-1,8)) if broad else .95
            if len(members) < 2:
                # 决策池为空时不能假设任一现有商品是正确答案。
                # 仅对回答后重新生成唯一可行提案的机会作情景估计。
                fill = (.97 if q["kind"]=="check" else
                        .94 if broad else .69 if not members else .92)
                tail = fill * max(finish(b-1,.035,revise).values())
            else:
                rest = tuple(j for j in available if i != j)
                buckets = partition(q["groups"], members)
                if len(buckets)==1:
                    return 0.
                vs = [(len(k)/len(members),future(k,rest,b-1,depth-1)) for k in buckets]
                # 污染邻域：回答分支概率的四分之一可被移到最难的分支。
                tail = (1-contamination)*sum(p*v for p,v in vs) + contamination*min(v for _,v in vs)
            return survival*fidelity*tail - .012

        scores = {("pause",-1):0.}
        if can_offer:
            scores.update(finish(horizon, .53 if tentative else base, revise))
        for i in candidates:
            scores[queries[i]["kind"],i] = question(i,root,candidates,horizon,3)
        best = max(scores, key=scores.get)
        return best, scores[best], scores

    unbounded, _, _ = solve(True)
    actual, _, scores = solve(False)
    if regime == "fixed44" and enough:
        if ready:
            actual = ("renew" if revise else "offer",-1)
        elif candidates:
            i = min(candidates,key=lambda i:(queries[i]["kind"]!="field",cost(i),i))
            actual = queries[i]["kind"],i
    elif regime == "blind44":
        actual = unbounded
    return dict(action=actual[0], index_q=actual[1], score=round(scores[actual],6),
                baseline=unbounded[0], altered=actual!=unbounded,
                values={f"{k}/{i}":round(v,6) for (k,i),v in scores.items()})
