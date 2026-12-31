"""第二批独立开发。"""
from .tide_run import emit,experiment

if __name__=="__main__":
    emit(experiment(("clear","archive","recur","rise","switch","thin"),
         ("serial","raw","timed","plan","delay","gain","spare","separate",
          "pause","later","longer","noextra","equal"),510800,6,24576,512))
