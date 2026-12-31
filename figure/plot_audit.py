"""从冻结的 CPU 汇总绘图。按提示、授权成本及复验分列。"""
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
    return json.loads((root.parent/"docs"/"audit"/file).read_text(encoding="utf-8"))

prompt=read("prompt67.json")
hold=read("main70.json")
budget=read("sweep70.json")
rep=read("switch72.json")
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


def show(ax,i,value,lo,hi,color,mark="o",pad=.35):
    ax.plot([lo,hi],[i,i],lw=1.15,color=color)
    ax.plot(value,i,mark,ms=4.1,color=color)
    ax.text(hi+pad,i,f"{value:+.2f}",va="center",fontsize=6.45,color=color)

panel(a,"a","推荐式追问的平均影响",["正常核实","后轮失真","无法检出"])
key(a,-.29,blue,"s","公开改口")
key(a,.24,green,"o","新增要求")
for i,case in enumerate(("good","weak","blind")):
    for name,col,marker,dy in (("public",blue,"s",-.16),("new",green,"o",.16)):
        v,l,h=prompt["cases"][case]["diff"][name]
        show(a,i+dy,v,l,h,col,marker,1.8)
        out.append(["a",case,name,"","",v,l,h])
a.set(xlim=(-3,49),xticks=(0,10,20,30,40),xlabel="推荐式减中性提问（百分点）")
panel(b,"b","在线校准策略的成功率差",["固定两次","固定三次","中性自适应","无残差修正","合并来源","固定申请率"],
      "v70 减各对照，六类情景等权")
b.axvline(0,ls=(0,(4,3)),color=grey,lw=.7)
for i,k in enumerate(("t2","t3","neutral","raw","binary","flat")):
    v,l,h=hold["total"][k]["success"]
    col=green if l>0 else orange if h<0 else muted
    show(b,i,v,l,h,col,pad=.42)
    out.append(["b",k,"success","","",v,l,h])
b.set(xlim=(-2.5,10.6),xticks=[-2,0,2,4,6,8,10],xlabel="成功率差（百分点）")
panel(c,"c","审计名额与实际写入",["0%","3.125%","6.25%","12.5%","25%"])
key(c,-.29,green,"s","严格成功")
key(c,.24,orange,"s","误写")
for i,(cap,cell) in enumerate(budget["cells"].items()):
    s=dict(zip(budget["keys"],cell["dav"]["total"]))
    n=budget["n"]*budget["reps"]
    x=0
    for metric,col in (("success",green),("wrong",orange)):
        length=100*s[metric]/n
        c.barh(i,length,height=.53,left=x,color=col)
        x+=length
        out.append(["c",cap,metric,s[metric],n,length,"",""])
    c.text(x+1.5,i,f'{100*s["success"]/n:.2f}',va="center",fontsize=6.55)
c.set(xlim=(0,85),xticks=[0,20,40,60,80],xlabel="占该档全部客户的比例（%）")
panel(d,"d","依据旧错选择追问方式",["原六类","迁移三类","强诱发","十类合计"],
      "v72 减 v70，使用新客户配对复验")
d.axvline(0,ls=(0,(4,3)),color=grey,lw=.7)
for i,k in enumerate(("first","transfer","stress","all")):
    v,l,h=rep["diffs"]["dav"][k]["success"]
    col=green if l>0 else orange if h<0 else muted
    show(d,i,v,l,h,col,pad=.39)
    out.append(["d",k,"success","","",v,l,h])
d.set(xlim=(-3.5,3.4),xticks=range(-3,4),xlabel="成功率差（百分点）")
fig.text(.026,.051,"a、b、d 的横线表示按 16 个独立重复计算的近似 95% 区间。a 用每组 1/16 的完整历史估计新增要求。",fontsize=6.6,color=muted)
fig.text(.026,.021,"b 的主比较为固定三次。c 各档共用 131,072 人，条末数字为成功率。d 用 1,310,720 人复验，强诱发为构造情形。",fontsize=6.6,color=muted)
with (root/"audit.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm_or_rate","metric","count_or_net","n","percent_or_pp","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"audit_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"audit.pdf",facecolor="white")
fig.savefig(root/"audit.svg",facecolor="white")
fig.savefig(root/"audit.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"audit.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
