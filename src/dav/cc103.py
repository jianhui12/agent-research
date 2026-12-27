"""Unconditional product-first resampling: strong prompt-only control."""


def select(view, train):
    out = list(view.old)
    for i in range(3):
        value = view.ask(i,"a")
        if value is not None:
            out[i] = value
    return out
