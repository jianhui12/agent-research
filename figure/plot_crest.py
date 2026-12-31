"""同一预算下能否既恢复服务又减少误写。交互工具层证据单列。"""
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
    return json.loads((root.parent/"docs"/"crest"/file).read_text(encoding="utf-8"))

main=read("main119.json")
live=read("test114.json")
patch=read("patch120.json")
dark,muted,light="#182F40","#496476","#E2E9ED"
green,blue,orange,grey="#006F68","#4061A0","#AB5121","#91A7B3"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.3,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,"legend.frameon":False,
    "axes.labelpad":4,"axes.labelcolor":dark,"axes.edgecolor":muted,"xtick.color":dark,
    "ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.5,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(181/25.4,165/25.4))
fig.subplots_adjust(left=.15,right=.953,top=.86,bottom=.17,wspace=.66,hspace=.94)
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


pairs=[("spread","均匀抽查"),("fixed","常规批次"),("private","分开核查"),("mix","原混合"),("serial","原串行")]


def effect(ax,letter,key,title,xlabel):
    panel(ax,letter,title,[k for a,k in pairs],"加密抽查减各对照，224 条主场景客户流")
    data=[main["stats"]["surge/"+k][key] for k,z in pairs]
    lo=min(0,min(x[1] for x in data))
    hi=max(0,max(x[2] for x in data))
    width=hi-lo
    ax.axvline(0,color=grey,lw=.8,zorder=0)
    ax.set_xlim(lo-.065*width, hi+.37*width)
    for j,(x,y,z) in enumerate(data):
        color=green if (y>0 if key=="pp" else z<0) else orange if (z<0 if key=="pp" else y>0) else muted
        ax.errorbar(x,j,xerr=np.array([[x-y],[z-x]]),fmt="o",ms=4.5,color=color,lw=1.25,capsize=2)
        ax.text(hi+.335*width,j,f"{x:+.1f}",ha="right",va="center",fontsize=7.1)
        out.append([letter,pairs[j][0],key,x,y,z])
    ax.set_xlabel(xlabel)
    ax.set_xticks([x for x in ax.get_xticks() if lo-.065*width<=x<=hi+.04*width])


effect(a,"a","pp","完整成功率提高了多少","成功率差（百分点）")
effect(b,"b","wrong10k","误写代价如何变化","每万到访误写差（笔）")
panel(c,"c","独立核验涨价后的服务损失",["1.25 份","2 份","3 份"],"预算固定 512 份，同一批客户与故障")
for j,part in enumerate(("main","double","triple")):
    data=read(part+"119.json")
    rows=sum([v for k,v in data["paired"].items() if k.endswith("/surge")],[])
    value=sum(z[0] for z in rows)*100/(len(rows)*data["n"])
    c.barh(j,value,height=.48,color=green)
    c.text(value+1.6,j,f"{value:.1f}%",va="center")
    out.append(["c",part,"surge percentage",value,None,None])
c.set_xlabel("完整成功率（%）")
c.set_xticks([0,20,40,60,80])
c.set_xlim(0,100)

panel(d,"d","同样一次签收，如何修改订单",["Qwen3 8B","Gemma 2 9B"],"每模型 168 笔，均以外部数据库终态评分")
for j,k in enumerate(("qwen3:8b","gemma2:9b")):
    vals=[live["results"][k]["out"]["always"][0],live["results"][k]["out"]["bound"][0],
          patch[k]["modes"]["source"][0]]
    for i,(v,name,col) in enumerate(zip(vals,("模型重写","重写后绑定","保留未改项"),(grey,blue,green))):
        d.barh(j+(i-1)*.244,100*v/168,height=.186,color=col,label=name if j==0 else None)
        d.text(100*v/168+1.9,j+(i-1)*.244,str(v),va="center",fontsize=6.3)
        out.append(["d",k,name,v,None,None])
d.set_xlim(0,117)
d.set_xticks([0,25,50,75,100])
d.set_xlabel("完整成功率（%），柱旁为成功单数")
d.legend(ncol=3,loc="upper center",bbox_to_anchor=(.45,-.34),handlelength=.92,
         handletextpad=.35,columnspacing=.8,borderpad=.05,fontsize=6.1)
fig.text(.027,.027,"a、b 的横线为整流配对重抽的 95% 区间。a–c 为受控中文模拟。d 为模型参与的英语菜单任务，使用脚本客户和零售工具副本。",fontsize=6.3,color=muted)
with (root/"crest.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm","metric","value","lo","hi"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"crest_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"crest.pdf",facecolor="white")
fig.savefig(root/"crest.svg",facecolor="white")
fig.savefig(root/"crest.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"crest.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
