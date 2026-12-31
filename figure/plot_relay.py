"""从冻结的 CPU 汇总绘图。比较重启、未预告复发与证据成本。"""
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
    return json.loads((root.parent/"docs"/"relay"/file).read_text(encoding="utf-8"))

main=read("main96.json")
cost=read("cost98.json")
shift=read("shift97.json")
long=read("long99.json")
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


def metric(data,arm,field="success",keep=None):
    j = data["fields"].index(field)
    rows=[r for name,group in data["paired"].items() if name.endswith("/"+arm)
          and (keep is None or name.split("/")[0] in keep) for r in group]
    if field=="early":
        return sum(row[j]>0 for row in rows),len(rows)
    return sum(row[j] for row in rows),len(rows)*data["n"]


def forest(ax,letter,title,source,rows,lim,ticks):
    panel(ax,letter,title,[label for name,label in rows],"完整成功率差及 95% 配对区间")
    ax.axvline(0,c=grey,lw=.7)
    for j,(k,label) in enumerate(rows):
        v,lo,hi=source[k]["mean"]
        col=green if lo>0 else orange if hi<0 else blue
        ax.plot([lo,hi],[j,j],lw=1.55,c=col)
        ax.plot(v,j,marker="o",ms=4.2,c=col)
        ax.text(hi+(lim[1]-lim[0])*.024,j,f"{v:+.2f}",va="center",color=col,fontsize=6.55)
        out.append([letter,k,"pp","","",v,lo,hi])
    ax.set(xlim=lim,xticks=ticks,xlabel="完整成功率之差（百分点）")


panel(a,"a","七场景主确认中的恢复与误开",
      ["连续 14 次","旧检验","稳健混合","相同间隔","主方案","取消投影"],
      "括号内为修复前曾解锁的流数，共 112 条")
for j,arm in enumerate(["streak","v90","pace","matched","wide","loose"]):
    num,n=metric(main,arm)
    x=100*num/n
    early,N=metric(main,arm,"early")
    a.barh(j,x,height=.47,color=orange if early else green if arm in ("wide","loose") else grey)
    a.text(x+1.5,j,f"{x:.1f}  ({early})",fontsize=6.55,color=dark,va="center")
    out.append(["a",arm,"rate",num,n,x,"",""])
    out.append(["a",arm,"premature",early,N,100*early/N,"",""])
a.set(xlim=(0,73),xticks=[0,15,30,45,60],xlabel="完整成功率（%）")

forest(b,"b","主动停写相对仅靠公开信号的效果",shift["ci"],
       [("surprise","轻微复发"),("relapse","两次复发"),("pulses","三次复发"),
        ("silent","换期后复发"),("clean","无故障"),("monitor/wide","全部")],
       (-4,30),[0,5,10,15,20,25])

forest(c,"c","新定价方案对不同基线的效果",cost["ci"],
       [("priced/pace","稳健混合"),("priced/wide","主方案"),
        ("priced/loose","取消投影"),("priced/mixed","同定价混合"),("priced/zero","无固定费")],
       (-2,10.5),[-2,0,2,4,6,8])

panel(d,"d","长流中提高核验额度的效果",["五次换期","三次复发","换期后复发","三组合计"])
key(d,-.29,blue,"D","768 份")
key(d,.34,green,"o","1,536 份")
for j,cat in enumerate(["frequent","pulses","silent","all"]):
    keep=["frequent","pulses","silent"] if cat=="all" else [cat]
    for h,(level,mk,col) in enumerate([("low","D",blue),("high","o",green)]):
        ok,n=metric(long[level],"sentinel",keep=keep)
        x=100*ok/n
        y=j-.18+.36*h
        d.plot([0,x],[y,y],lw=1.12,color=col)
        d.plot(x,y,marker=mk,color=col,ms=4.4)
        d.text(x+2.4,y,f"{x:.1f}",fontsize=6.55,va="center",color=col)
        out.append(["d",cat+"_"+level,"rate",ok,n,x,"",""])
d.set(xlim=(0,60),xticks=[0,15,30,45,60],xlabel="完整成功率（%）")
fig.text(.026,.039,"均为 CPU 模拟。a、b、c 每流 24,576 人，各场景分别有 16、24、20 条流。d 每流 49,152 人，每场景 16 条，未计入外源失效组。",fontsize=6.5,color=muted)
with (root/"relay.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm_or_rate","metric","count_or_net","n","percent_or_pp","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"relay_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"relay.pdf",facecolor="white")
fig.savefig(root/"relay.svg",facecolor="white")
fig.savefig(root/"relay.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"relay.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
