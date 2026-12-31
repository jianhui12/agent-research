"""冻结比较与分场景配对。"""
from .tide_run import experiment,emit
from .tide_stats import contrasts

SCENES=("clear","archive","recur","rise","switch","thin")
ARMS=("pause","serial","timed","parallel","solo","slowraw","plan","raw")


def summary(d):
    return contrasts(d,"pause",ARMS,"serial",SCENES)


if __name__=="__main__":
    d=experiment(SCENES,ARMS,531000,24,24576,512)
    d["ci"]=summary(d)
    emit(d)
