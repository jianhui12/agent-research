"""新客户开发试验。"""
import json
from .panel_run import run

if __name__ == "__main__":
    print(json.dumps(run(["ordinary", "blind", "rotate", "queues", "shock"],
                         ["adaptive", "joint", "noTrust", "prefix3", "three", "always"],
                         range(176050, 176054), 8192), sort_keys=True, separators=(",", ":")))
