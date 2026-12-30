"""从冻结的 CPU 汇总绘图。面板 d 仅按未修订实际写入作为分母。"""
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

data=json.loads((root.parent/"docs"/"commit"/"bench52.json").read_text(encoding="utf-8"))["regimes"]
std=data["standard"]
dark,muted,light="#182F40","#496476","#E2E9ED"
green,blue,orange,grey="#006F68","#4061A0","#AB5121","#91A7B3"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.3,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,"legend.frameon":False,
    "axes.labelpad":4,"axes.labelcolor":dark,"axes.edgecolor":muted,"xtick.color":dark,
    "ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.5,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(181/25.4,143/25.4))
fig.subplots_adjust(left=.15,right=.953,top=.86,bottom=.16,wspace=.68,hspace=.92)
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


def pct(row,num,den,panel,group,arm):
    val=100*row[num]/row[den]
    out.append([panel,group,arm,num,den,row[num],row[den],val])
    return val


labels=["立即审批","固定复核","v51","受限短策略","v52"]
panel(a,"a","严格完成率",labels,"标准条件，每个策略 24,576 人")
panel(b,"b","每百名客户的误写数",labels,"以全部客户为分母，包含未执行者")
for i,arm in enumerate(["now","once","v51","fixed_cert","v52"]):
    row=std["overall"][arm]
    color=green if arm=="v52" else blue if arm=="fixed_cert" else muted
    for ax,metric,end,code in [(a,"success",80,"a"),(b,"wrong",24,"b")]:
        value=pct(row,metric,"n",code,"standard",arm)
        ax.barh(i,value,height=.45,color=color)
        ax.text(value+end*.024,i,f"{value:.1f}",va="center",color=color,fontsize=6.9)
        ax.set(xlim=(0,end),xticks=np.linspace(0,end,5))
a.set_xlabel("严格完成率（%）")
b.set_xlabel("误写数（笔 / 百人）")
panel(c,"c","不同步数预算下的严格完成率",["4 步","6 步","8 步"])
key(c,-.27,blue,"s","受限短策略")
key(c,.28,green,"o","v52")
for i,h in enumerate(["4","6","8"]):
    x=[pct(std["by_h"][h][arm],"success","n","c",h,arm) for arm in ["fixed_cert","v52"]]
    c.plot(x,[i,i],color=grey,lw=1.1)
    c.plot(x[0],i,"s",color=blue,ms=4.2)
    c.plot(x[1],i,"o",color=green,ms=4.5)
    c.text(x[1]+1.8,i,f"+{x[1]-x[0]:.1f}",va="center",fontsize=6.8,color=green)
c.set(xlim=(36,90),xticks=[40,50,60,70,80,90],xlabel="严格完成率（%）")
panel(d,"d","未修订写入的条件错误率",["标准","流失增多","容易批准","线索反转"])
key(d,-.28,green,"o","v52")
key(d,.095,orange,"^","赔率翻倍留余量")
d.axvline(10,color=muted,linestyle=(0,(3,3)),lw=.7)
for i,regime in enumerate(["standard","rush","acquiescent","shift"]):
    x=[pct(data[regime]["overall"][arm],"wrong","direct","d",regime,arm)
       for arm in ["odds2","v52"]]
    d.plot(x,[i,i],color=grey,lw=1.1)
    d.plot(x[0],i,"^",color=orange,ms=4.5)
    d.plot(x[1],i,"o",color=green,ms=4.5)
    d.text(x[1]+.65,i,f"{x[1]:.1f}",va="center",fontsize=6.8,color=green)
d.set(xlim=(0,28),xticks=[0,5,10,15,20,25],xlabel="条件错误率（%）")
fig.text(.026,.048,"合成双商品交易。每个场景 24,576 人，三个预算层各 8,192 人。各策略在同一场景内按客户配对。",fontsize=6.75,color=muted)
fig.text(.026,.018,"c 中数字为完成率净增的百分点。d 中虚线为标准场景的 10% 风险上限，点旁标注 v52 的观测值。",fontsize=6.75,color=muted)
with (root/"commit.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","group","arm","numerator","denominator","count","n","percent"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"commit_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"commit.pdf",facecolor="white")
fig.savefig(root/"commit.svg",facecolor="white")
fig.savefig(root/"commit.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"commit.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
