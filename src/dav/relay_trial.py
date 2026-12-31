from .relay_run import run, emit
from .relay_stats import report

SCENES = ("clean","mild","varied","cluster","long","archive","permanent")
ARMS = ("v90","streak","pace","joint","bridge","wide","matched","single","loose")


def summarize(d):
    return report(d, "wide", ("pace","joint","bridge","matched","single","loose","v90","streak"), "pace")


if __name__ == "__main__":
    d=run(SCENES, ARMS, 396100, 16)
    d["ci"]=summarize(d)
    emit(d)
