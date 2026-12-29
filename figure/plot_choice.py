"""绘制两组独立配对结果。输入仅限复核后的匿名汇总。"""
from pathlib import Path
import csv
import json
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

sys.path.insert(0,str(Path.home()/".codex"/"skills"/"nature-figure"/"scripts"))
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    require_matplotlib_panel_alignment=None

root=Path(__file__).resolve().parent
def read(key):
    d=json.loads((root.parent/"docs"/"choice"/(key+".json")).read_text(encoding="utf-8"))
    assert d["target"]=="v44" and d["ledger"]["study"]==key
    return d

panels=[read("choice44"),read("extra44")]
assert [x["n"] for x in panels]==[54,168]
names=[("v44","联合决策"),("fixed44","固定分步"),("blind44","忽略软预算"),
       ("freeze44","冻结重授权"),("v43","v0.11.43"),("plain","普通基线")]
colors=["#15685F","#3E5992"]
dark,muted,light="#1F3545","#486274","#DFE7EA"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.2,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,
    "legend.frameon":False,"axes.labelpad":5,"axes.labelcolor":dark,"axes.edgecolor":muted,
    "xtick.color":dark,"ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.6,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(180/25.4,145/25.4))
fig.subplots_adjust(left=.151,right=.969,top=.865,bottom=.145,wspace=.52,hspace=.70)
out=[]
def axis(ax,letter,title):
    ax.text(-.384,1.17,letter,transform=ax.transAxes,fontsize=10,weight="bold",va="center")
    ax.text(-.284,1.17,title,transform=ax.transAxes,fontsize=8.5,weight="bold",va="center")
    ax.tick_params(axis="y",pad=4)
    ax.set_axisbelow(True)

rate_upper=max(100*d["arms"][a]["strict"]/d["n"] for a,_ in names for d in panels)
rate_limit=max(30,10*np.ceil((rate_upper+9)/10))
span=max(abs(v) for a,_ in names[1:] for d in panels for v in d["pairs"][a]["strict"]["delta_pp"])
bound=max(5,5*np.ceil((span+2)/5))
for j,(d,color,group) in enumerate(zip(panels,colors,["原库新账户","合成新账户"])):
    a,b=grid[:,j]
    n=d["n"]
    key=d["ledger"]["study"]
    axis(a,"ab"[j],group+"的严格完成率（n = "+str(n)+"）")
    axis(b,"cd"[j],group+"的组内配对差")
    for i,(arm,lab) in enumerate(names):
        m=d["arms"][arm]["strict"]
        x=100*m/n
        y=len(names)-1-i
        col=color if i==0 else muted
        a.barh(y,x,height=.52,color=col if i==0 else "#A6B8C4",zorder=2)
        a.text(x+rate_limit*.022,y,f"{x:.1f}",va="center",color=col,fontsize=6.8)
        out.append([key,arm,"strict_percent",n,m,x,"",""])
        if i==0:
            continue
        v=d["pairs"][arm]["strict"]
        assert sum(v["wtl"])==n
        diff,lo,hi=v["delta_pp"]
        assert abs(diff-100*(d["arms"]["v44"]["strict"]-m)/n)<.01
        b.plot([lo,hi],[y,y],lw=1.6,color=color if i==1 else muted,
               solid_capstyle="round",zorder=2)
        b.scatter([diff],[y],c=color if i==1 else muted,marker="o" if i==1 else "s",
                  s=32 if i==1 else 17,edgecolor="white",linewidth=.5,zorder=3)
        out.append([key,arm,"v44_minus_control_pp",n,"",diff,lo,hi])
    a.set(xlim=(0,rate_limit),ylim=(-.5,5.5),xlabel="严格完成率（%）")
    a.set_yticks(range(5,-1,-1),[x[1] for x in names])
    a.xaxis.set_major_locator(MaxNLocator(nbins=5,steps=[1,2,5,10]))
    b.set_yticks(range(4,-1,-1),[x[1] for x in names[1:]])
    b.axvline(0,color="#96A8B3",lw=.9,zorder=0)
    b.set(xlim=(-bound,bound),ylim=(-.5,4.5),xlabel="联合决策减对照（百分点）")
    b.xaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True,steps=[1,2,4,5,10]))
fig.text(.026,.031,"每个账户对应一项任务，客户由语言模型扮演。横线为按客户配对自举 5,000 次的 95% 区间，圆点标示主比较。",fontsize=6.65,color=muted)
with (root/"choice44.csv").open("w",encoding="utf-8",newline="") as fh:
    w=csv.writer(fh)
    w.writerow(["panel","arm","metric","n","count","estimate","lower","upper"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"alignment.json",tolerance_pt=1.5,
                                      gutter_tolerance_pt=1.5,strict=True)
for kind in ("pdf","svg","png"):
    fig.savefig(root/("choice44."+kind),dpi=300,facecolor="white")
plt.close(fig)
svg=root/"choice44.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
