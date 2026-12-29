"""逐步重建可行动作。保留澄清、改案、未决答复和执行各自需要的动作槽。"""
from collections import Counter
from functools import lru_cache
from math import isfinite
from .choice_value import partition


def decide(n, questions, slots, seconds, *, stage="open", uncertain=False,
           verbose=False, pressure=False, retry=False, fixed=False, renew_weight=.68):
    """估值只选择问题或待核准方案。没有授权、工具调用或任务来源入口。"""
    if (stage not in ("ready","open","propose","renew","retry","blocked") or
            type(slots) is not int or type(n) is not int or not 0<=n<=64 or
            stage not in ("open","blocked") and n!=1 or not isfinite(seconds)
            or not 0<=renew_weight<=1):
        raise ValueError("bad decision")
    if any(q["kind"] not in ("field","joint","check") or len(q["groups"])!=n
           or type(q["fields"]) is not int or q["fields"]<1 for q in questions):
        raise ValueError("bad projection")
    askable = stage not in ("retry","renew","blocked") and slots>=4 and seconds>=4.
    eligible = tuple(range(len(questions))) if askable else ()
    ready = stage in ("ready","propose","renew","retry")
    # 一律先过硬约束。宽裕视野只用于同状态的决策敏感性，不给真实策略加预算。
    feasible = slots>=3 and seconds>=2.
    window = min(8,slots,3+int((seconds-2.)//1.5)) if feasible else 0
    indices = tuple(range(n))
    def evaluate(horizon, hurry):
        @lru_cache(None)
        def disclosure(b, mode, risk, terminal):
            if b<3:
                return 0.
            tight = b==3 or hurry
            short = mode in ("fast","retry")
            survival = (.96 if tight else .98) if short else (.80 if tight else .99)
            # 一次未决回答也要再发整份披露；修订须能重建后重新申请。
            # 在评估树中深度各限一次且二者互斥，真实对话在下一步重新求解。
            recover = second = 0.
            if not terminal and b>=4:
                recover = renew_weight * disclosure(b-1,"renew",.05,True)
                if retry:
                    second = .46 * disclosure(b-1,"retry",.05,True)
            # 短问可能少读条件，长复述可能产生又一段无法明确判读的回复。
            fidelity = .89 if short else .955
            unclear = (.12 if short else .37) if verbose else (.085 if short else .07)
            def value(u, d):
                ok = (1-d)*fidelity + d*second
                return survival*((1-u)*ok + u*(recover-.18)) - .01
            return min(value(u,d) for u in (.65*risk,min(.85,1.25*risk))
                       for d in (.75*unclear,min(.8,1.25*unclear)))

        def leaf(b, r=.055):
            return max(0., *(disclosure(b,m,r,False) for m in ("offer","fast")))

        @lru_cache(None)
        def branch(members, available, b, depth):
            if b<3:
                return 0.
            if len(members)==1:
                return leaf(b)
            if b<4 or not depth:
                return 0.
            return max([0.]+[question(i,members,available,b,depth) for i in available])

        def question(i,members,available,b,depth):
            q = questions[i]
            wide = q["kind"]=="joint"
            if b<4:
                return 0.
            survival = .83 if hurry or b==4 else .97
            fidelity = max(.55,.97-.055*min(8,q["fields"]-1)) if wide else .95
            if len(members)<2:
                fill = .96 if q["kind"]=="check" else (.94 if wide else .91 if members else .70)
                future = fill*leaf(b-1,.035)
            else:
                bins = partition(q["groups"],members)
                if len(bins)<2:
                    return 0.
                rest = tuple(j for j in available if j!=i)
                values = [(len(x)/len(members),branch(x,rest,b-1,depth-1)) for x in bins]
                future = .75*sum(p*v for p,v in values)+.25*min(v for p,v in values)
            return survival*fidelity*future-.012

        scores={("pause",-1):0.}
        if feasible and ready:
            if stage in ("renew","retry"):
                scores[stage,-1]=disclosure(horizon,stage,.055,True)
            else:
                r=.48 if stage=="propose" else .30 if uncertain else .08
                for mode in ("offer","fast"):
                    scores[mode,-1]=disclosure(horizon,mode,r,False)
        for i in eligible:
            scores[questions[i]["kind"],i]=question(i,indices,eligible,horizon,3)
        return max(scores,key=scores.get),scores

    ample,_=evaluate(8,False)
    actual,scores=evaluate(window,pressure)
    if fixed and feasible:
        if stage in ("ready","renew","retry"):
            actual=("offer" if stage=="ready" else stage,-1)
        elif eligible:
            i=min(eligible,key=lambda j:(questions[j]["kind"]!="field",
                  max(Counter(questions[j]["groups"]).values(),default=0),j))
            actual=questions[i]["kind"],i
        else:
            actual="pause",-1
    return dict(action=actual[0],index_q=actual[1],score=round(scores[actual],6),
                values={f"{k}/{i}":round(v,6) for (k,i),v in scores.items()},
                baseline=ample[0],altered=actual!=ample,window=window,phase=stage,
                verbose=verbose,pressure=pressure,uncertain=uncertain)
