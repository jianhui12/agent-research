"""A disagreement must be supported by the offset-first answer."""


def select(view, train):
    out = list(view.old)
    for i,old in enumerate(view.old):
        a = view.ask(i,"a")
        if a is not None and a != old and a == view.ask(i,"b"):
            out[i] = a
    return out
