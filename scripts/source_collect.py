"""Generate missing requests, or collect a fresh development/confirmation batch."""
from functools import partial
from pathlib import Path
import json

from collect_commit import parser, collect
from dav.source_bank import SIZE, SEED, previous, build


def main():
    p=parser()
    p.add_argument("--kind",choices=SIZE,required=True)
    p.add_argument("--src")
    p.add_argument("--pilot")
    p.add_argument("--freeze",type=Path)
    a=p.parse_args()
    info=dict(template="commit_bank.step/a",verify="real_pilot.prompt/verify")
    digest=None
    if a.kind in ("smoke","dev"):
        digest,records=previous(a.kind,a.src,a.pilot,a.digest,a.image)
    else:
        records=[None]*SIZE[a.kind]
    if a.kind=="hold":
        f=json.loads(a.freeze.read_text())
        assert f["n"]==SIZE["hold"] and f["seed"]==SEED["hold"]
        info["freeze"]=f
    collect(a,enumerate(records),len(records),SEED[a.kind],digest,a.kind,
            partial(build,kind=a.kind),info)


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    main()
