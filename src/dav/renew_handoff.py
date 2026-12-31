"""重审机制的专门试验。"""
import json
from .renew_run import run

SCENES = ("cold", "handoff", "partial")
ARMS = ("risk", "safe", "defer", "exact", "restart", "branch")


if __name__ == "__main__":
    print(json.dumps(run(SCENES, ARMS, 386100, 24), separators=(",", ":"), sort_keys=True))
