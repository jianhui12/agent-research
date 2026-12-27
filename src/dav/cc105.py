"""A deliberately factorized baseline for the replacement decision."""


def events(train):
    return [(old,d,y) for episode in train for _,old,d,y in episode
            if d["a"] is not None and d["a"] != old]


def estimate(items):
    n = len(items)
    old = (1+sum(o==y for o,d,y in items))/(n+3)
    new = (1+sum(d["a"]==y for o,d,y in items))/(n+3)
    return (1-old)*new, old*(1-new)


def gate(view, estimate, items, penalty=3):
    out = list(view.old)
    fix, harm = estimate(items)
    view.info.append(dict(n=len(items),fix=fix,harm=harm))
    for i,old in enumerate(view.old):
        a = view.ask(i,"a")
        if a is not None and a!=old and fix > penalty*harm:
            out[i] = a
    return out


def select(view,train):
    return gate(view,estimate,events(train))
