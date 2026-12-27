"""Price measured tool reads at the current binding and the unforced closure."""
from .goal142 import forced
from .goal147 import gains
from .goal149 import resolve


def trigger(z,p):
    fixed=forced(z)
    if fixed is not None:
        return fixed
    gain=gains(z,p)
    change=1-1/z.peers
    model=z.cost+change*z.future_cost
    fee=model+p["tool"]+change*p["tool_future"]
    p.update(gain=gain,model=model,fee=fee,flip=(gain>=.008*model and gain<.008*fee))
    return gain>=.008*fee
