"""An in-process or fresh-process SQL tool, both executing the same query."""
import json
from random import Random
import sqlite3
import subprocess
import sys


def query(case,tier,i,ps):
    route=".".join(map(str,ps))
    hard=tier=="hard" or Random(f"{case}/difficulty/{i}").randrange(3)==0
    g=Random(f"{case}/{i}/{route}")
    right=g.choice((2,3,4)) if hard else 1
    count=7 if hard else 4
    rows=[]
    tags=g.sample(["LARK","LOFT","LAVA","LAMP","LACE","LYNX","LINX","LENS","LIME","LIFT","LUNA"],count)
    for j in range(count):
        zone,state=("E","open") if j<right else g.choice((("W","open"),("E","held"),("W","held")))
        rows.append([zone,state,g.choice(("red","blue","gold")),tags[j]])
    g.shuffle(rows)
    db=sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE desk(stage INTEGER,route TEXT,id INTEGER,zone TEXT,state TEXT,band TEXT,tag TEXT,PRIMARY KEY(stage,route,id))")
        db.executemany("INSERT INTO desk VALUES (?,?,?,?,?,?,?)",
                       [(i,route,j+1,*row) for j,row in enumerate(rows)])
        return [list(row) for row in db.execute(
            "SELECT id,zone,state,band,tag FROM desk WHERE stage=? AND route=? ORDER BY id",(i,route))]
    finally:
        db.close()


def read(t,i,ps):
    args=[t["case"],t["tier"],i,ps]
    if t["mode"]=="direct":
        return query(*args)
    assert t["mode"]=="process"
    raw=subprocess.run([sys.executable,"-I","-B","-S",__file__],
        input=json.dumps(args),text=True,capture_output=True,check=True,timeout=15)
    return json.loads(raw.stdout)


if __name__=="__main__":
    print(json.dumps(query(*json.load(sys.stdin))))
