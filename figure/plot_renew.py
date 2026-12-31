"""从冻结的 CPU 汇总绘图。比较尾部服务、恢复与误写代价。"""
from pathlib import Path
import csv
import json
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


root=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.home()/".codex"/"skills"/"nature-figure"/"scripts"))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment=None

def read(file):
    return json.loads((root.parent/"docs"/"renew"/file).read_text(encoding="utf-8"))

main=read("main85.json")
cost=read("cost87.json")
same=read("same88.json")
ci=read("stats87.json")
dark,muted,light="#182F40","#496476","#E2E9ED"
green,blue,orange,grey="#006F68","#4061A0","#AB5121","#91A7B3"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.3,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,"legend.frameon":False,
    "axes.labelpad":4,"axes.labelcolor":dark,"axes.edgecolor":muted,"xtick.color":dark,
    "ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.5,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(181/25.4,160/25.4))
fig.subplots_adjust(left=.15,right=.953,top=.86,bottom=.14,wspace=.66,hspace=.92)
a,b,c,d=grid.flat
out=[]


def panel(ax,letter,title,labels,note=None):
    ax.text(-.395,1.32,letter,transform=ax.transAxes,fontsize=10,weight="bold",va="center")
    ax.text(-.29,1.32,title,transform=ax.transAxes,fontsize=8.4,weight="bold",va="center")
    if note:
        ax.text(-.29,1.125,note,fontsize=6.75,color=muted,transform=ax.transAxes,va="center")
    ax.set_yticks(range(len(labels)),labels)
    ax.tick_params(axis="y",pad=5)
    ax.set_ylim(len(labels)-.48,-.48)
    ax.set_axisbelow(True)
    ax.grid(False)


def key(ax,x,color,marker,lab):
    ax.plot(x,1.125,marker=marker,ms=4,color=color,transform=ax.transAxes,clip_on=False)
    ax.text(x+.055,1.125,lab,va="center",transform=ax.transAxes,fontsize=6.8)



scenes=["ordinary","blind","queues","switch","normal","recovery","tail"]
labels=["常规","双审盲点","弱答复缺失","周期冲击","存档正常","失效后恢复","持续失效"]


def aggregate(data,arm):
    rows=[r for name,r in data["rows"].items() if name.endswith("/"+arm)]
    return {f:sum(r.get(f,0) for r in rows) for f in ("success","wrong","writes","n","used")}


panel(a,"a","完整成功率的改善集中在恢复阶段",labels,"相对 v79 的变化，点和 95% 配对区间")
a.axvline(0,color=grey,lw=.7)
for j,name in enumerate(scenes):
    v,lo,hi=ci["main/"+name]["mean"]
    tone=green if v>0 else orange
    a.plot([lo,hi],[j,j],color=tone,lw=1.6)
    a.plot(v,j,marker="o",ms=4.6,color=tone)
    row=main["rows"][name+"/risk"]
    delta=row["success"]-main["rows"][name+"/legacy"]["success"]
    out.append(["a",name,"change_pp",delta,row["n"],v,lo,hi])
a.set(xlim=(-7,27),xticks=[-5,0,5,10,15,20,25],xlabel="完整成功率之差（百分点）")

panel(b,"b","最差四分之一客户流的表现",["v79","仅批次","早期隔离","不缩批","完整方案"])
key(b,-.29,blue,"D","尾部均值")
key(b,.34,green,"o","总体均值")
for y,arm in enumerate(["legacy","base","full","filter","risk"]):
    raw=[sorted(e[0] for e in main["paired"][s+"/"+arm]) for s in scenes]
    low=sum(sum(r[:4]) for r in raw)
    allgood=sum(sum(r) for r in raw)
    x1,x2=100*low/(28*24576),100*allgood/(112*24576)
    b.plot([x1,x2],[y,y],lw=1.3,color=grey)
    for x,count,n,mk,col,sign,metric in [(x1,low,28*24576,"D",blue,-1,"tail"),(x2,allgood,112*24576,"o",green,1,"mean")]:
        b.plot(x,y,marker=mk,ms=4.3,color=col)
        b.text(x+sign*.5,y,f"{x:.1f}",va="center",ha="right" if sign<0 else "left",fontsize=6.55,color=col)
        out.append(["b",arm,metric,count,n,x,"",""])
b.set(xlim=(49.2,65),xticks=[50,53,56,59,62,65],xlabel="完整成功率（%）")

panel(c,"c","相同旧订单下的恢复试验",["不回查","精确重启","线性增权","分支更新"])
key(c,-.29,green,"o","整段受损")
key(c,.35,blue,"D","间歇受损")
for j,arm in enumerate(["frozen","rebuild","linear","split"]):
    for k,(name,mk,col) in enumerate([("handoff","o",green),("partial","D",blue)]):
        z=same["rows"][name+"/"+arm]
        x=z["success"]/z["n"]*100
        y=j+.36*(k-.5)
        c.plot([0,x],[y,y],color=col,lw=1.)
        c.plot(x,y,marker=mk,ms=4.3,color=col)
        c.text(x+2.4,y,f"{x:.1f}",va="center",color=col,fontsize=6.5)
        out.append(["c",arm+"_"+name,"mean",z["success"],z["n"],x,"",""])
c.set(xlim=(0,86),xticks=[0,20,40,60,80],xlabel="接管前后全部客户的完整成功率（%）")

panel(d,"d","外部证据用量与成功率",["v79","已知准确","加入探测","完整方案","缩减名额"],"括号内为每千位客户实际使用的裁定次数")
for j,arm in enumerate(["legacy","tight","gate","risk","trim"]):
    r=aggregate(cost,arm)
    x,z=100*r["success"]/r["n"],1000*r["used"]/r["n"]
    col=green if arm=="risk" else blue if arm=="gate" else grey
    d.barh(j,x,height=.54,color=col)
    d.text(x+1.8,j,f"{x:.1f}  ({z:.1f})",va="center",fontsize=6.5)
    out.append(["d",arm,"mean",r["success"],r["n"],x,"",""])
    out.append(["d",arm,"per_1000",r["used"],r["n"],z,"",""])
d.set(xlim=(0,93),xticks=[0,20,40,60,80],xlabel="完整成功率（%）")
fig.text(.027,.035,"结构化模拟，每流 24,576 名客户。a、b 每场景 16 条流，c 为 32 条，d 为 12 条。各场景等权，区间按整条流配对重抽。",fontsize=6.5,color=muted)
with (root/"renew.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm_or_rate","metric","count_or_net","n","percent_or_pp","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"renew_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"renew.pdf",facecolor="white")
fig.savefig(root/"renew.svg",facecolor="white")
fig.savefig(root/"renew.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"renew.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
