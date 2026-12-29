"""独立核对匿名汇总计数、配对显著性及图中数字。无需模型。"""
import csv
import json
from math import comb
from pathlib import Path

import pytest

from dav.lattice_compare import CONFIG, holm


ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/"docs"/"lattice"/(name+".json")).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(CONFIG))
def test_prespecified_endpoints(name):
    table=read(name)
    a,b,sha=CONFIG[name]
    ledger=table["ledger"]
    assert ledger["study"]==name and ledger["sha"].startswith(sha)
    assert ledger["sha256"]==read("paired")["studies"][name]["raw_sha256"]
    assert table["n"]==table["replay"]["calls"]["clone_equal"]==192
    assert table["target"]==a and table["replay"]["empty"]["reward"]==0
    for k,x in table["arms"].items():
        if k!="plain":
            assert x["ticket_fail"]==x["after_stop"]==0
            assert x["strict"]<=x.get("exact_disclosed_users",0)<=x["pool_exact_users"]
        assert table["replay"]["scores"][k]["score"]==x["strict"]
        assert table["lattice"]["arms"][k]["wrong_write"]==x["extra_effects_users"]
        assert sum(y[k]["strict"] for key,y in table["lattice"]["strata"].items()
                   if key.startswith("op/"))==x["strict"]
        if k==a:
            continue
        pair=table["pairs"][k]["strict"]
        win,tie,loss=pair["wtl"]
        assert win+loss+tie==192
        assert win-loss==table["arms"][a]["strict"]-x["strict"]
        p=2*sum(comb(win+loss,j) for j in range(min(win,loss)+1))/2**(win+loss)
        assert pair["p"]==pytest.approx(min(1,p),abs=1.e-14)
    assert table["pairs"][b]["strict"]["p"]==read("paired")["primary"][name]


def test_three_primary_comparisons_and_figure_source():
    paired=read("paired")
    assert holm(paired["primary"])==pytest.approx(paired["holm"])
    tables={name:read(name) for name in CONFIG}
    assert len({x["ledger"]["panel"] for x in tables.values()})==3
    with (ROOT/"figure"/"lattice.csv").open(encoding="utf-8",newline="") as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==7*len(tables)
    for row in rows:
        x=tables[row["panel"]]
        a,k=row["arm"],row["metric"]
        assert int(row["n"])==x["n"]
        if row["control"]:
            expected=x["pairs"][row["control"]]["strict"]["delta_pp"]
            assert [float(row[t]) for t in ("percent_or_pp","lower_pp","upper_pp")]==expected
        else:
            assert x["arms"][a][k]==int(row["count"])
            assert float(row["percent_or_pp"])==pytest.approx(int(row["count"])*100/x["n"])
