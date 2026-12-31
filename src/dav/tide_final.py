"""受控中文与迁移压力确认。"""
from .tide_run import experiment,emit
from .tide_stats import contrasts

MAIN=("clear","archive","recur","rise","switch","thin","shift")
STRESS=("burst","blind","hide","persistent")
ARMS=("mix","pause","flow","discount","once","serial","slowraw")


def summary(d):
    out=contrasts(d,"mix",ARMS,"pause",MAIN)
    return out


if __name__=="__main__":
    d=experiment(MAIN+STRESS,ARMS,542000,20,24576,512,"dialog")
    d["ci"]=summary(d)
    emit(d)
