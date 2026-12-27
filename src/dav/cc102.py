"""Stage a blind product-first candidate for an old FAIL only."""


def select(view, train):
    out = list(view.old)
    for i,old in enumerate(view.old):
        if view.ask(i,"q") == "fail":
            new = view.ask(i,"a")
            if new is not None:
                out[i] = new
    return out
