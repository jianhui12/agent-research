"""冻结后的新键主试验。"""
import json
from .renew_run import run

SCENES = ("ordinary", "blind", "queues", "switch", "normal", "recovery", "tail")
ARMS = ("legacy", "base", "full", "risk", "filter", "safe", "common")
START = 385100
REPS = 16


if __name__ == "__main__":
    print(json.dumps(run(SCENES, ARMS, START, REPS), separators=(",", ":"), sort_keys=True))
