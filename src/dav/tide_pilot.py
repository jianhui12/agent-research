"""第二批开发及独立复测。"""
from .tide_run import emit,experiment

def rerun(start):
    return experiment(("clear","archive","recur","rise","switch","thin"),
         ("serial","raw","timed","plan","delay","gain","spare","separate",
          "pause","later","longer","noextra","equal"),start,6,24576,512)


if __name__=="__main__":
    import sys
    emit(rerun(563000 if "--fresh" in sys.argv else 510800))
