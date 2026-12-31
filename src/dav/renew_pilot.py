import json
from .renew_run import run

if __name__ == "__main__":
    print(json.dumps(run(["ordinary", "switch", "cold", "recovery", "tail"],
                         ["full", "filter", "risk", "safe", "exact", "defer"],
                         384100, 4), sort_keys=True, separators=(",", ":")))
