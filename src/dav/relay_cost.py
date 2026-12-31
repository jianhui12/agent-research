from .relay_run import run,emit
from .relay_trial import SCENES
from .relay_stats import report, compare

ARMS = ("priced","zero","loose","wide","pace","mixed")


def summarize(d):
    out = report(d,"priced",ARMS[1:],"zero")
    out["loose/wide"] = compare(d,"loose","wide")
    return out


if __name__ == "__main__":
    d=run(SCENES,ARMS,398100,20)
    d["ci"]=summarize(d)
    emit(d)
