"""从冻结的 CPU 汇总绘图。主图标明独立流的区间、累计错误和恢复分段。"""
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
    return json.loads((root.parent/"docs"/"stream"/file).read_text(encoding="utf-8"))

hold=read("hold63.json")
recover=read("recover64.json")
trace=read("trace64.json")
dark,muted,light="#182F40","#496476","#E2E9ED"
green,blue,orange,grey="#006F68","#4061A0","#AB5121","#91A7B3"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.3,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,"legend.frameon":False,
    "axes.labelpad":4,"axes.labelcolor":dark,"axes.edgecolor":muted,"xtick.color":dark,
    "ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.5,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(181/25.4,155/25.4))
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


def diff(ax,rows):
    ax.axvline(0,ls=(0,(4,3)),lw=.7,color=grey)
    for i,(name,x,lo,hi) in enumerate(rows):
        col=green if lo>0 else orange if hi<0 else muted
        ax.plot((lo,hi),(i,i),color=col,lw=1.15)
        ax.plot(x,i,"o",color=col,ms=4)
        ax.text(hi+.90,i,f"{x:+.2f}",va="center",fontsize=6.45,color=col)
        out.append(["a" if ax is a else "b",name,"success_pp","","",x,lo,hi])
    ax.set(xlim=(-5.5,18.2),xticks=[-5,0,5,10,15],xlabel="成功率差（百分点）")


panel(a,"a","双信号与不同授权方案的差异",["固定两次","固定三次","固定四次","仅用旧稿","仅用相邻","关闭抽查"],
      "双信号减各对照，六种情景等权")
diff(a,[(k,*hold["intervals"][k]["success"]) for k in ["two","three","four","old","pair","free"]])
panel(b,"b","用户与渠道变化的影响",["稳定","客群变动","后轮持续","仅第三轮","联合漂移","对照失配"],
      "各情景分别比较双信号与固定两次")
rows=[]
for case,t in hold["cells"].items():
    if case=="censor":
        continue
    delta=np.array([100*(x[0]-y[0])/hold["n"] for x,y in zip(t["both"]["raw"],t["two"]["raw"])])
    x=delta.mean()
    half=2.13145*delta.std(ddof=1)/np.sqrt(len(delta))
    rows.append([case,x,x-half,x+half])
diff(b,rows)
panel(c,"c","两条流的累计误写越界",["后轮持续","联合漂移"])
key(c,-.29,blue,"s","抽查上界")
key(c,.19,orange,"o","实际误写")
for i,(seed,t) in enumerate(trace["detail"].items()):
    clock,writes,wrong,paid,upper=t["peak"]
    c.plot((upper,wrong),(i,i),lw=1.05,color=grey)
    for name,x,col,mark,dx,ha in [("upper",upper,blue,"s",-7,"right"),("wrong",wrong,orange,"o",7,"left")]:
        c.plot(x,i,mark,ms=5,color=col)
        c.text(x+dx,i,f"{x:.1f}" if name=="upper" else str(x),va="center",ha=ha,fontsize=7,color=col)
        out.append(["c",seed,name,x,writes,"","",""])
c.set(xlim=(0,180),xticks=[0,45,90,135,180],xlabel="差额最大时的累计笔数")
panel(d,"d","渠道恢复后的成功率",["告警后停查","继续查旧稿","查证后重启","固定两次","固定三次"],
      "第 3,585 至 6,144 位客户，共 40,960 人")
for i,k in enumerate(("both","watch","restart","two","three")):
    data=recover["data"]["return"][k]
    n=2560*len(data)
    good=sum(r[recover["keys"].index("tail_ok")] for r in data)
    x=100*good/n
    d.barh(i,x,height=.52,color=green if k=="restart" else blue if i<2 else grey)
    d.text(x+1.45,i,f"{x:.1f}",va="center",fontsize=6.8)
    out.append(["d",k,"tail_ok",good,n,x,"",""])
d.set(xlim=(0,85),xticks=[0,20,40,60,80],xlabel="严格成功率（%）")
fig.text(.026,.051,"a、b 基于 589,824 名模拟客户。横线为 16 个独立区组或流的配对 95% 区间。正值表示双信号完成更多。",fontsize=6.6,color=muted)
fig.text(.026,.021,"c 展示主臂 96 条流中曾越过抽查上界的两条。d 采用独立模拟器，后两种监测方案有相同的旧稿抽样安排。",fontsize=6.6,color=muted)
with (root/"stream.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm_or_rate","metric","count_or_net","n","percent_or_pp","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"stream_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"stream.pdf",facecolor="white")
fig.savefig(root/"stream.svg",facecolor="white")
fig.savefig(root/"stream.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"stream.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
