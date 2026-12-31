"""从冻结的 CPU 汇总绘图。比较盲审迁移、时间窗口与重启服务。"""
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
    return json.loads((root.parent/"docs"/"tide"/file).read_text(encoding="utf-8"))

main=read("trial105.json")
dialog=read("final108.json")
blind=read("blind100.json")
age=read("age107.json")
dark,muted,light="#182F40","#496476","#E2E9ED"
green,blue,orange,grey="#006F68","#4061A0","#AB5121","#91A7B3"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.3,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,"legend.frameon":False,
    "axes.labelpad":4,"axes.labelcolor":dark,"axes.edgecolor":muted,"xtick.color":dark,
    "ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.5,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(181/25.4,160/25.4))
fig.subplots_adjust(left=.15,right=.953,top=.86,bottom=.14,wspace=.66,hspace=.94)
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


def points(ax, letter,title,note,items,den,metric):
    panel(ax,letter,title,[l[1] for l in items],note)
    for i,(k,l,n) in enumerate(items):
        v=100*n/den
        ax.plot([0,v],[i,i],color=light,lw=4.2,solid_capstyle="round")
        ax.plot(v,i,marker="o",color=blue,ms=4.6,zorder=4)
        ax.text(v+5,i,f"{v:.2f}" if 0<v<100 else f"{v:.0f}",va="center",fontsize=6.9)
        out.append([letter,k,n,den,v,"",""])
    ax.set(xlim=(-4,129),xticks=[0,25,50,75,100],xlabel=metric)


def diff(ax,letter,title,note,stats,labels,lims,ticks):
    panel(ax,letter,title,[row[1] for row in labels],note)
    ax.axvline(0,color=grey,lw=.8,ls="--")
    for j,(k,l) in enumerate(labels):
        v,lo,hi=stats["ci"][k]["pp"]
        col=green if lo>0 else orange if hi<0 else blue
        ax.plot([lo,hi],[j,j],lw=1.55,c=col)
        ax.plot(v,j,marker="o",ms=4.4,c=col)
        ax.text(lims[1]-.15,j,f"{v:+.2f}",ha="right",va="center",fontsize=6.9,color=col)
        out.append([letter,k,"","",v,lo,hi])
    ax.set(xlim=lims,xticks=ticks,xlabel="完整成功率差（百分点）")


points(a,"a","审查者的检出率随任务而变","Qwen3 8B，每组 64 个错误提案",
       [(k,l,blind["summary"][k]["detect"]) for k,l in
        [("direct","地址错误"),("edit","连续修订"),("opaque","失真摘要"),("source","原始要求")]],
       64,"错误提案检出率（%）")

points(b,"b","较晚取证减少危险放行","风险缓升，每项 16,000 条序列",
       [(w+str(j),l,age["counts"]["ramp"][w][j]) for w,j,l in
        [("front",1,"早期未校正"),("front",0,"早期校正"),
         ("back",1,"末段未校正"),("back",0,"末段校正")]],age["total"],"危险时通过率（%）")
b.set_xlim(-2,61)
b.set_xticks([0,15,30,45,60])
for label in b.texts:
    if label.get_transform()==b.transData:
        x,y=label.get_position()
        label.set_x(x-2.5)

diff(c,"c","结构化订单中的恢复代价","改进调度（pause）减各对照，144 条流",main,
    [("pause/timed","首版时效"),("pause/solo","分开取证"),("pause/plan","短冷却"),
     ("pause/slowraw","忽略年龄"),("pause/serial","串行参考")],(-9,20),[-8,-4,0,4,8,12])
diff(d,"d","中文订单中的成功率变化","随机委托与节流（mix）减各对照，140 条流",dialog,
    [("mix/pause","改进调度"),("mix/once","分开取证"),("mix/flow","只节流"),
     ("mix/discount","只随机化"),("mix/serial","串行参考")],(-7.4,10),[-6,-3,0,3,6])
fig.text(.027,.040,"a 为合成订单的离线模型盲审。b 为独立序列诊断。c、d 为两批闭环模拟，横线为场景内按客户流配对重抽的 95% 区间。",fontsize=6.5,color=muted)
with (root/"tide.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm_or_rate","count","n","percent_or_pp","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"tide_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"tide.pdf",facecolor="white")
fig.savefig(root/"tide.svg",facecolor="white")
fig.savefig(root/"tide.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"tide.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
