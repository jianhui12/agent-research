"""补充比较，按上限降配额，并把已知外源正确性及状态探测交给旧算法。"""
import json
from .renew_run import run
from .renew_trial import SCENES

ARMS = ("legacy", "tight", "gate", "filter", "risk", "trim", "mute")

if __name__ == "__main__":
    print(json.dumps(run(SCENES, ARMS, 387100, 12), sort_keys=True, separators=(",", ":")))
