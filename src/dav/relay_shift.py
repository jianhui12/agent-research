"""未预告复发。"""
from .relay_run import run, emit
from .relay_stats import report

SCENES = ("surprise","relapse","pulses","silent","clean")
ARMS = ("wide","monitor","trip")


def summarize(d):
    return report(d,"monitor",("wide","trip"),"wide")


if __name__ == "__main__":
    d=run(SCENES,ARMS,397100,24)
    d["ci"]=summarize(d)
    emit(d)
