"""从冻结的 CPU 汇总绘图。完成、写入和按执行前缀展开的风险分别标明分母。"""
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
    return json.loads((root.parent/"docs"/"revise"/file).read_text(encoding="utf-8"))["results"]


original=read("bench55.json")
moving=read("moving56.json")
robust=read("envelope57.json")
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


panel(a,"a","核实次数与严格完成率",["最多一次","最多两次","按需核实"])
key(a,-.29,blue,"s","全部客户")
key(a,.19,green,"o","需更正至少两次")
for i,arm in enumerate(("single","two","v55")):
    pool=[original[m]["overall"][arm] for m in ("base","flip","quiet")]
    xs=[]
    for num,den,col,mark in (("success","n",blue,"s"),("multi_ok","multi",green,"o")):
        k,n=[sum(t[key] for t in pool) for key in (num,den)]
        x=100*k/n
        xs.append(x)
        a.plot(x,i,mark,color=col,ms=4.6)
        a.text(x+(2 if col==blue else -2),i,f"{x:.1f}",ha="left" if col==blue else "right",
               va="center",color=col,fontsize=6.8)
        out.append(["a",arm,num,k,n,x,"",""])
    a.plot(xs,[i,i],color=grey,lw=.85,zorder=0)
a.set(xlim=(20,85),xticks=[20,40,60,80],xlabel="严格完成率（%）")

panel(b,"b","预留重授权机会的收益",["10%","45%","85%"],"按获批后新增配送要求的概率分组")
b.axvline(0,color=grey,lw=.75,ls="--")
for i,p in enumerate(("0.1","0.45","0.85")):
    r=moving[p]["paired"]
    x=100*r["delta"]
    lo,hi=np.array(r["ci"])*100
    color=orange if x<0 else green
    b.errorbar(x,i,xerr=[[x-lo],[hi-x]],fmt="o",ms=4.7,color=color,capsize=2,lw=1.)
    b.text(max(.22,hi+.23),i,f"{x:+.2f}",ha="left",va="center",fontsize=6.8,color=color)
    out.append(["b",p,"v56_minus_reactive",r["win"]-r["loss"],r["win"]+r["loss"]+r["tie"],x,lo,hi])
b.set(xlim=(-1.6,6.65),xticks=[-1,0,1,2,3,4,5,6],xlabel="严格完成率净差（百分点）")

adaptive=read("calibration58.json")
panel(c,"c","不同核实条件下的交易结果",["v55","仅拦截","v57","全范围","v58"])
key(c,-.28,green,"s","严格完成")
key(c,.22,orange,"s","误写")
for i,(arm,source) in enumerate([("v55",robust),("intercept",robust),("v57",robust),
                                  ("fixed",adaptive),("v58",adaptive)]):
    rows=[batch["arms"][arm] for family in source.values() for batch in family.values()]
    n=sum(row["n"] for row in rows)
    offset=0
    for k,color in [("success",green),("wrong",orange)]:
        count=sum(row[k] for row in rows)
        x=100*count/n
        c.barh(i,x,left=offset,color=color,height=.48)
        offset+=x
        out.append(["c",arm,k,count,n,x,"",""])
    c.text(offset+1.25,i,f"{offset:.1f}",va="center",fontsize=6.7)
c.axhline(2.5,ls=(0,(3,3)),color=grey,lw=.55)
c.set(xlim=(0,82),xticks=[0,20,40,60,80],xlabel="占全部客户的比例（%）")
panel(d,"d","最不利执行前缀的条件错单率",["v55","v57","校准过期","v58"],"逐模型展开，虚线为 10% 风险上限")
d.axvline(10,ls=(0,(4,3)),lw=.75,color=muted)
for i,(arm,source) in enumerate([("v55",robust),("v57",robust),
                                  ("old",adaptive),("adaptive",adaptive)]):
    x=100*max(batch["exact"][arm]["max_write"] for family in source.values()
              for batch in family.values())
    col=orange if x>10 else green
    d.barh(i,x,height=.42,color=col)
    d.text(max(12.5,x+1.7),i,f"{x:.2f}",va="center",fontsize=6.7,color=col)
    out.append(["d",arm,"max_write","","",x,"",""])
d.set(xlim=(0,103),xticks=[0,20,40,60,80,100],xlabel="条件错单率（%）")
fig.text(.026,.049,"a 使用三个设计场景。b 为相对被动重签的配对差，横线表示 95% 区间。c 中条末数字为写入率。",fontsize=6.75,color=muted)
fig.text(.026,.019,"c 中分隔线上下为两批独立客户，每批 98,304 人。全范围为 v57 同规则复验。d 使用模型概率，未按写入量平均。",fontsize=6.75,color=muted)
with (root/"revise.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm_or_rate","metric","count_or_net","n","percent_or_pp","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"revise_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"revise.pdf",facecolor="white")
fig.savefig(root/"revise.svg",facecolor="white")
fig.savefig(root/"revise.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"revise.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
