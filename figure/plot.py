"""从完整聚合结果绘制配对差及流程到达人数。只作报告，不运行模型。"""
from pathlib import Path
import csv
import json
import sys
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

sys.path.insert(0, str(Path.home()/".codex"/"skills"/"nature-figure"/"scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

root = Path(__file__).resolve().parent
def data(name):
    return json.loads((root.parent/"docs"/"pre"/(name+".json")).read_text(encoding="utf-8"))

metrics = data("pre41")["metrics"]
diagnosis = data("diagnosis")
assert metrics["n"]==24 and metrics["sha256"]==diagnosis["ledger"]["sha256"]
assert metrics["strict_pairs"]["v40"]==diagnosis["strict_pairs"]["v41_v40"]
navy, teal, slate, grid = "#203749","#00776F","#50708B","#DFE7EC"
mpl.rcParams.update({
    "font.family":"sans-serif", "font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7, "axes.spines.right":False,
    "axes.spines.top":False, "axes.spines.left":False, "axes.linewidth":0.65,
    "legend.frameon":False, "axes.labelpad":5, "axes.labelcolor":navy, "axes.edgecolor":slate,
    "xtick.color":navy,"ytick.color":navy,"text.color":navy,"axes.unicode_minus":False,
    "xtick.major.size":2.4,"xtick.major.width":0.6,"ytick.major.size":0,
})
fig, (a,b) = plt.subplots(1,2,figsize=(180/25.4,86/25.4))
fig.subplots_adjust(left=.150,right=.956,top=.745,bottom=.245,wspace=.57)
for letter, ax, title in zip("ab",(a,b),("严格完成率的配对差","同一批客户到达各阶段的人数")):
    ax.text(-.39,1.30,letter,transform=ax.transAxes,weight="bold",fontsize=10,va="center")
    ax.text(-.28,1.30,title,transform=ax.transAxes,fontsize=8.4,weight="bold",va="center")
    ax.tick_params(axis="y",pad=6)
    ax.grid(axis="x",color=grid,linewidth=.5)
    ax.set_axisbelow(True)

source=[]
comparisons=[("v40","v0.11.40"),("plain","普通基线"),("joint41","仅联合推理"),
             ("confirm41","仅主动确认"),("freeze41","禁用重授权")]
a.text(-.28,1.10,"v0.11.41 减去各对照，横线为 95% 区间",transform=a.transAxes,fontsize=6.6)
a.axvline(0,color="#9AA9B2",lw=.9,zorder=1)
span=15.
for i,(arm,label) in enumerate(comparisons):
    diff=metrics["strict_pairs"][arm]
    x,lo,hi=diff["delta_pp"]
    assert lo<=x<=hi and sum(diff["wtl"])==24
    span=max(span,abs(lo),abs(hi))
    y=4-i
    color=teal if i==0 else slate
    a.plot([lo,hi],[y,y],lw=1.45,color=color,zorder=2,solid_capstyle="round")
    a.scatter([x],[y],s=30 if i==0 else 20,c=color,edgecolors="white",linewidth=.6,zorder=4)
    source.append(["a",arm,"v41_diff_pp",x,lo,hi,24])
span=np.ceil(span/5)*5+3
a.set(xlim=(-span,span),ylim=(-.5,4.5),xlabel="严格完成率差（百分点）")
a.xaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True,steps=[1,2,4,5,10]))
a.set_yticks(range(4,-1,-1),[x[1] for x in comparisons])

stages=[("correct_order","正确查单"),("draft","正确方案"),("disclosed","正式披露"),
        ("valid","有效授权"),("strict","严格完成")]
for arm,label,color,marker,offset in [("v40","v0.11.40",slate,"s",.145),("v41","v0.11.41",teal,"o",-.145)]:
    values=[diagnosis["funnel"]["all"][arm].get(k,0) for k,_ in stages]
    assert values[-1]==metrics["details"][arm]["chain"]["strict"]
    ys=np.arange(4,-1,-1)+offset
    b.scatter(values,ys,s=17,c=color,marker=marker,label=label,zorder=4)
    for (k,_),x,y in zip(stages,values,ys):
        b.text(x+1.05,y,str(x),color=color,va="center",fontsize=6.25)
        source.append(["b",arm,k,x,"","",24])
b.set(xlim=(-1,28),ylim=(-.5,4.5),xticks=[0,6,12,18,24],xlabel="模拟客户数（共 24 人）")
b.set_yticks(range(4,-1,-1),[s[1] for s in stages])
b.legend(loc="center left",bbox_to_anchor=(-.10,1.115),ncol=2,handletextpad=.15,columnspacing=1.4)
fig.text(.024,.038,"每个新账户对应一笔构造交易。按客户配对自举 5,000 次。各阶段按人去重，正式披露与有效授权仅计正确方案。",fontsize=6.55,color=slate)
with (root/"source.csv").open("w",encoding="utf-8",newline="") as f:
    wr=csv.writer(f)
    wr.writerow(["panel","arm","metric","value","ci_low","ci_high","n"])
    wr.writerows(source)
fig.canvas.draw()
require_matplotlib_panel_alignment(fig,json_out=root/"alignment.json",tolerance_pt=1.5,
                                   gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"DAV41.pdf",facecolor="white")
fig.savefig(root/"DAV41.svg",facecolor="white")
fig.savefig(root/"DAV41.png",dpi=300,facecolor="white")
plt.close(fig)
