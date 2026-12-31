"""分布不确定时如何使用一半核实名额。多幅图按相互独立的证据层解释。"""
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


def read(stem):
    return json.loads((root.parent/"docs"/"recur"/(stem+".json")).read_text(encoding="utf-8"))


exact=read("exact127")["fixed_length"][0]
cover=read("cover130")
rates=read("sim129")
robust=next(x for x in read("blind128")["robust"] if x["b"]==4)
formal=read("test126")
replay=read("replay138")["models"]
dark,muted,light="#142D3F","#425E72","#D8E3EA"
green,blue,orange="#006E61","#325D9E","#AB4F1E"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.4,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.6,"legend.frameon":False,
    "axes.labelpad":4,"axes.labelcolor":dark,"axes.edgecolor":muted,"xtick.color":dark,
    "ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.4,"xtick.major.width":.55,"ytick.major.size":0,"svg.hashsalt":"recur-124"})
fig,grid=plt.subplots(2,2,figsize=(182/25.4,157/25.4))
fig.subplots_adjust(left=.146,right=.946,top=.857,bottom=.158,wspace=.57,hspace=.96)
a,b,c,d=grid.flat
out=[]


def panel(ax,key,title,sub,direction="y"):
    ax.set_axisbelow(True)
    if direction=="y":
        ax.grid(axis=direction,color=light,linewidth=.5)
    ax.text(-.327,1.33,key,transform=ax.transAxes,fontsize=10.2,fontweight="bold",va="center")
    ax.text(-.2,1.33,title,transform=ax.transAxes,fontsize=8.5,fontweight="bold",va="center")
    ax.text(-.2,1.145,sub,transform=ax.transAxes,fontsize=6.7,va="center",color=muted)


def lines(ax,key,x,one,two,labels):
    for i,values in enumerate((one,two)):
        ax.plot(x,values,color=(green,orange)[i],lw=1.32,ls=("-","--")[i],marker=("o","s")[i],
                markersize=3.9,markeredgewidth=.9,markerfacecolor=(green,"white")[i],label=labels[i])
        for j,v in zip(x,values):
            out.append([key,labels[i],int(j),v,None,None])
    ax.set_xticks(x)
    ax.set_ylabel("最坏漏失（笔）")
    ax.legend(ncol=2,loc="upper center",bbox_to_anchor=(.48,-.31),fontsize=6.8,handletextpad=.34,
              handlelength=1.45,borderpad=.04,columnspacing=1.05)


panel(a,"a","不知道段数上限的代价","48 笔交易，核实 24 笔，转述失真最多 16 笔")
lines(a,"a",np.arange(1,9),exact["curve"],exact["best"],("同一跨类策略","各类最优"))
a.set(ylim=(0,14),yticks=(0,4,8,12),xlabel="失真段数上限")
panel(b,"b","签收也漏报时的最坏损失","至多四段失真，允许部分签收重复转述错误")
lines(b,"b",np.arange(5),robust["blind"][:5],
      [cover["oracle"]["4/"+str(i)][0] for i in range(5)],("原跨类策略","按上限重算"))
b.set(ylim=(6,17),yticks=(6,8,10,12,14,16),xlabel="付费签收的共同漏报上限（次）")

panel(c,"c","结构化模拟的成功率差","跨类策略减去隔单核实，每组 64 条独立客户流","x")
for y,(name,row) in enumerate(zip(("八段","四段","两段","单段"),rates["delta"]["strata"][::-1])):
    t,low,hi=row
    v=t*100/393216
    c.errorbar(v,y,xerr=[[v-low],[hi-v]],color=green,fmt="o",capsize=3.5,capthick=.85,ms=3.2,lw=1.1)
    c.text(v+.5,y,f"{v:+.2f}",va="center",fontsize=6.8)
    out.append(["c",name,"pp",v,low,hi])
c.set(ylim=(-.6,3.6),yticks=range(4),yticklabels=("八段","四段","两段","单段"),xlim=(0,15.3),
      xticks=(0,3,6,9,12,15),xlabel="完整成功率差（百分点）")

panel(d,"d","中文修订任务的完整成功率","每模型 384 位模拟顾客，半预算签收","x")
labels=("隔单核实","跨类策略")
for j,(model,name) in enumerate((("gemma2:9b","Gemma 2"),("qwen3:8b","Qwen3"))):
    stats=formal["stats"][model]["arms"]
    for i,arm in enumerate(("even","regret")):
        count=replay[model]["counts"][arm][0]
        assert sum(stats[1-i][0])==count
        pct=100*count/384
        yy=j+(i-.5)*.31
        d.barh(yy,pct,.27,color=(blue,green)[i],label=labels[i] if j==0 else None)
        d.text(pct+1.5,yy,str(count),fontsize=6.9,va="center")
        out.append(["d",arm,name,count,None,None])
d.set_xlim(0,114)
d.set_xticks((0,25,50,75,100))
d.set_yticks((0,1),("Gemma 2","Qwen3"))
d.set_ylim(-.5,1.5)
d.set_xlabel("成功率（%），柱旁为成功笔数")
d.legend(ncol=2,loc="upper center",bbox_to_anchor=(.47,-.31),handlelength=1.2,
         handletextpad=.35,columnspacing=1.3,borderpad=.06,fontsize=6.8)
fig.text(.028,.027,"a、b 只计转述字段。c 为按客户流配对重抽的 95% 区间，部分短于标记。d 使用真实模型和零售工具副本，不合并两个模型的用户数。",
         color=muted,fontsize=6.45)
with (root/"recur.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","series","axis","value","low","high"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"recur_alignment.json",
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"recur.pdf",facecolor="white")
fig.savefig(root/"recur.svg",facecolor="white",metadata={"Date":None})
fig.savefig(root/"recur.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"recur.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
