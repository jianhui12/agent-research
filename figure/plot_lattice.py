"""已封闭的三批账户。候选覆盖、整单净差、重签对照与额外写入共用相同分母。"""
from pathlib import Path
import csv
import json
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator


root=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.home()/".codex"/"skills"/"nature-figure"/"scripts"))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment=None

names=["lattice47","field48","closure49"]
trials=[json.loads((root.parent/"docs"/"lattice"/(k+".json")).read_text(encoding="utf-8")) for k in names]
assert all(x["ledger"]["study"]==n and x["n"]==192 for x,n in zip(trials,names))
controls=["v46","v47","v47"]
labels=["双件  v47","混合  v48","双件  v49"]
dark,muted,light="#182F40","#496476","#E2E9ED"
green,blue,orange,grey="#006F68","#4061A0","#AB5121","#91A7B3"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.3,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,"legend.frameon":False,
    "axes.labelpad":4,"axes.labelcolor":dark,"axes.edgecolor":muted,"xtick.color":dark,
    "ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.5,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(181/25.4,136/25.4))
fig.subplots_adjust(left=.136,right=.967,top=.845,bottom=.16,wspace=.54,hspace=.93)
a,b,c,d=grid.flat
out=[]


def panel(ax,letter,title):
    ax.text(-.34,1.35,letter,transform=ax.transAxes,fontsize=10,weight="bold",va="center")
    ax.text(-.235,1.35,title,transform=ax.transAxes,fontsize=8.4,weight="bold",va="center")
    ax.set_yticks([2,1,0],labels)
    ax.tick_params(axis="y",pad=5)
    ax.set_ylim(-.51,2.51)
    ax.set_axisbelow(True)
    ax.grid(axis="x",color=light,lw=.6)


def key(ax,x,color,marker,lab):
    ax.plot(x,1.13,marker=marker,ms=4.3,color=color,transform=ax.transAxes,clip_on=False)
    ax.text(x+.054,1.13,lab,va="center",transform=ax.transAxes,fontsize=6.8)


panel(a,"a","正确交易在各阶段的覆盖率")
panel(b,"b","严格完成率相对主对照的净差")
panel(c,"c","开放重签相对冻结重签的净差")
panel(d,"d","写入偏离最终目标的人数")
key(a,-.21,blue,"s","候选池")
key(a,.17,orange,"^","准确披露")
key(a,.64,green,"o","严格完成")
key(d,-.18,grey,"s","同组主对照")
key(d,.46,green,"o","目标策略")
for ax,subtitle in [(b,"同组主对照依次为 v46、v47、v47"),(c,"每组均与本版的冻结重签策略配对")]:
    ax.text(-.21,1.13,subtitle,fontsize=6.9,color=muted,transform=ax.transAxes,va="center")
    ax.axvline(0,color=muted,lw=.7)

mx,limits=0,{}
for i,(name,t,ref) in enumerate(zip(names,trials,controls)):
    v=t["target"]
    s=t["arms"][v]
    row=2-i
    a.hlines(row,100*s["strict"]/192,100*s["pool_exact_users"]/192,lw=1.25,color=grey)
    for metric,color,marker in [("pool_exact_users",blue,"s"),("exact_disclosed_users",orange,"^"),
                                ("strict",green,"o")]:
        value=s[metric]*100/192
        a.scatter(value,row,s=27,color=color,marker=marker,edgecolors="white",lw=.45,zorder=4)
        out.append([name,v,"",metric,s[metric],192,value,"",""])
    for ax,k in [(b,ref),(c,"freeze"+v[1:])]:
        est,lo,hi=t["pairs"][k]["strict"]["delta_pp"]
        ax.errorbar(est,row,xerr=[[est-lo],[hi-est]],color=green,marker="o",ms=4.7,
                    capsize=2.5,elinewidth=1.25,mew=.9,zorder=3)
        limits[ax]=max(limits.get(ax,0),abs(lo),abs(hi))
        out.append([name,v,k,"strict_difference_pp","",192,est,lo,hi])
    for k,off,color,marker in [(ref,.14,grey,"s"),(v,-.14,green,"o")]:
        n=t["arms"][k]["extra_effects_users"]
        mx=max(mx,n)
        d.hlines(row+off,0,n,color=color,lw=1.05)
        d.scatter(n,row+off,s=21,color=color,marker=marker,zorder=3)
        d.annotate(str(n),(n,row+off),xytext=(5,0),textcoords="offset points",
                   va="center",fontsize=6.9,color=dark)
        out.append([name,k,"","extra_effects_users",n,192,100*n/192,"",""])

a.set(xlim=(-1,100),xlabel="占同组 192 人的比例（%）")
a.set_xticks(np.arange(0,101,20))
bound=2*np.ceil((max(limits.values())+.6)/2)
for ax in [b,c]:
    ax.set(xlim=(-bound,bound),xlabel="严格完成率之差（百分点）")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True,steps=[1,2,4,5,10]))
d.set(xlim=(-.25,mx+.97),xlabel="至少一次偏离目标的客户数（人）")
d.xaxis.set_major_locator(MaxNLocator(nbins=6,integer=True))
fig.text(.026,.037,"各组使用不同合成客户。横线区间为 5,000 次客户级配对自举的 95% 区间。重签对照为探索性比较。",fontsize=6.8,color=muted)
with (root/"lattice.csv").open("w",encoding="utf-8",newline="") as stream:
    w=csv.writer(stream,lineterminator="\n")
    w.writerow(["panel","arm","control","metric","count","n","percent_or_pp","lower_pp","upper_pp"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"lattice_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"lattice.pdf",facecolor="white")
fig.savefig(root/"lattice.svg",facecolor="white")
fig.savefig(root/"lattice.png",dpi=600,facecolor="white")
plt.close(fig)
svg=root/"lattice.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
