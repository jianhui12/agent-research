"""承诺前抽查上界、留存后的旧版本核实告警。仅计算数值例与不变量。"""
import json
from math import ceil, exp, log

from .stream_guard import DELTA, LAMBDA, SENSITIVITY, SLOPE, START, Guard, charges


def factor(a, q, d, robust, wrong=True):
    c, u = charges(a, robust)
    hit = d if wrong else 0.
    return ((1-a)*exp(LAMBDA*int(wrong)) +
            a*(q*exp(-LAMBDA*u)+(1-q)*(hit*exp(-LAMBDA*c)+1-hit)))


def study():
    init = START-log(DELTA)/LAMBDA
    examples = []
    for robust in (False, True):
        for request in (.15, .25, .50, .80):
            a = Guard(robust).quote(request)
            hit, leave = charges(a, robust)
            examples.append(dict(robust=robust, request=request, a=a, hit=hit, leave=leave,
                                 worst=factor(a, 1 if robust else .15, SENSITIVITY, robust),
                                 censor=factor(a, .75, SENSITIVITY, robust)))
    return dict(lambda_=LAMBDA, slope=SLOPE, intercept=init,
                writes_for_ten_percent=ceil(init/(.10-SLOPE)), examples=examples)


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":")))
