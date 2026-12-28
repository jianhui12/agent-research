"""一次性评分，打印聚合，不将人工答案交给控制器。"""
import json
from collections import Counter
from fixture_preference36 import CASES
from test_conflict_preference import attempt

if __name__=="__main__":
    assert len(CASES)==30 and len(set(s for s,_ in CASES))==30
    out = {"v35":Counter(),"v36":Counter()}
    group = Counter()
    for s,expected in CASES:
        guesses,why = attempt(s)
        tag = "reject" if expected is None else "shown" if expected in ("101","102") else "outside"
        group[tag]+=1
        for label,g in zip(out,guesses):
            c = out[label]
            c["n"] += 1
            c["correct"] += int(g==expected)
            c[tag+"_correct"] += int(g==expected)
            c["false_draft"] += int(g is not None and g!=expected)
            c["miss"] += int(g is None and expected is not None)
            c["exact_proposal"] += int(g==expected and expected is not None)
        group["v36_win"] += int(guesses[1]==expected and guesses[0]!=expected)
        group["v36_loss"] += int(guesses[1]!=expected and guesses[0]==expected)
        group["v36_"+why] += 1
    print(json.dumps(dict(groups=group,scores=out),sort_keys=True))
