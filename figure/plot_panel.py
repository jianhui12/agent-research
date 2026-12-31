"""从冻结的 CPU 汇总绘图。比较正确成交、误写和回溯名额。"""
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
    return json.loads((root.parent/"docs"/"panel"/file).read_text(encoding="utf-8"))

main=read("main77.json")
other=read("transfer77.json")
limit=read("quota77.json")
ci=read("ci78.json")
last=read("recheck79.json")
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



names=["ordinary","blind","rotate","queues","shock","cluster","switch"]
labels=["常规","共同盲点","审计轮换","长延迟","核实失效","客群聚集","周期冲击"]
panel(a,"a","完成率的增益因场景而异",labels,"v77 动态核实减固定三轮，点和 95% 区间")
panel(b,"b","完成更多订单时也可能多写错",labels,"每万名客户的误写增量，负值表示减少")
for ax in (a,b):
    ax.axvline(0,color=grey,lw=.8,zorder=0)
    ax.axhline(4.5,color=light,lw=.8)
    for y in range(7):
        if ax==a:
            ax.plot([-20,24],[y,y],color=light,lw=.35,zorder=0)
for y,name in enumerate(names):
    group="main" if y<5 else "transfer"
    result=ci[group][name+"_static"]
    color=green if y<5 else blue
    lo,hi,x=[result[k] for k in ("low","high","delta")]
    a.plot([lo,hi],[y,y],lw=1.4,color=color)
    a.plot(x,y,marker="o" if y<5 else "D",ms=4.3,color=color)
    z=(main if y<5 else other)["rows"]
    n=z[name+"/guard"]["n"]
    net=z[name+"/guard"]["success"]-z[name+"/static"]["success"]
    out.append(["a",name,"success_delta_pp",net,n,x,lo,hi])
    er=result["wrong_delta"]*10000/n
    out.append(["b",name,"wrong_delta_per_10000",result["wrong_delta"],n,er,"",""])
    b.barh(y,er,color=orange if er>0 else green,height=.46)
    b.text(er+(3 if er>0 else -3),y,f"{er:+.1f}",va="center",ha="left" if er>0 else "right",fontsize=6.8)
a.set(xlim=(-21,25),xticks=[-20,-10,0,10,20],xlabel="完整成功率之差（百分点）")
b.set(xlim=(-83,83),xticks=[-60,-30,0,30,60],xlabel="误写增量（笔 / 万人）")

panel(c,"c","可信回溯名额限制服务能力",["96","192","384","768"])
key(c,-.29,green,"o","审计轮换")
key(c,.29,blue,"D","长延迟")
for k,(name,col,mk) in enumerate([("rotate",green,"o"),("queues",blue,"D")]):
    for y,div in enumerate((256,128,64,32)):
        z=limit["rows"][f"{name}-{div}/guard"]
        x=z["success"]/z["n"]*100
        yp=y+(k-.5)*.36
        c.plot([0,x],[yp,yp],lw=.95,color=col)
        c.plot(x,yp,marker=mk,ms=4.3,color=col)
        c.text(x+3.0,yp,f"{x:.1f}",va="center",fontsize=6.5,color=col)
        out.append(["c",f"{name}_{24576//div}","success_rate",z["success"],z["n"],x,"",""])
c.set(xlim=(0,93),xticks=[0,20,40,60,80],xlabel="完整成功率（%）",ylabel="每流回溯名额")

panel(d,"d","新客户复验中的成功与误写",["固定三轮","v77 动态","限制扣费","谨慎重审","两者结合"],"七类等权，括号内为每万名客户误写笔数")
for y,arm in enumerate(["static","guard","buffer","cautious","both"]):
    rows=[last["rows"][name+"/"+arm] for name in names]
    count,n,bad=[sum(z[f] for z in rows) for f in ("success","n","wrong")]
    val=count/n*100
    d.barh(y,val,height=.53,color=green if arm=="both" else blue if arm=="guard" else grey)
    d.text(val+2,y,f"{val:.1f}  ({bad/n*10000:.0f})",va="center",fontsize=6.6)
    out.append(["d",arm,"success_rate",count,n,val,"",""])
    out.append(["d",arm,"wrong_per_10000",bad,n,bad/n*10000,"",""])
d.set(xlim=(0,94),xticks=[0,20,40,60,80],xlabel="完整成功率（%）")
fig.text(.03,.029,"结构化模拟，每流 24,576 名客户。上排横线下为独立模拟器。每种场景 12 条流，按整条流配对重抽 10,000 次。",fontsize=6.65,color=muted)
with (root/"panel.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm_or_rate","metric","count_or_net","n","percent_or_pp","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"panel_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"panel.pdf",facecolor="white")
fig.savefig(root/"panel.svg",facecolor="white")
fig.savefig(root/"panel.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"panel.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
