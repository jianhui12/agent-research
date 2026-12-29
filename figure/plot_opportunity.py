"""绘制四组实测结果和完整路径的覆盖上界。输入仅限复核后的匿名汇总。"""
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
    path=root.parent/"docs"/"choice"
    stats,block=[json.loads((path/(prefix+key+".json")).read_text(encoding="utf-8"))
                 for prefix in ("","block_")]
    assert stats["ledger"]["sha256"]==block["ledger"]["sha256"]
    assert stats["ledger"]["study"]==key and stats["n"]==block["envelope"]["overall"]["n"]
    return stats,block

cohorts=["choice44","extra44","fresh45","proof46"]
labels=["v44 原库","v44 扩展","v45 新组","v46 新组"]
panels=list(map(read,cohorts))
assert [d["n"] for d,_ in panels]==[54,168,96,96]
dark,muted,light="#1F3545","#486274","#DFE7EA"
mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7.2,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,
    "legend.frameon":False,"axes.labelpad":5,"axes.labelcolor":dark,"axes.edgecolor":muted,
    "xtick.color":dark,"ytick.color":dark,"text.color":dark,"axes.unicode_minus":False,
    "xtick.major.size":2.6,"xtick.major.width":.6,"ytick.major.size":0})
fig,grid=plt.subplots(2,2,figsize=(181/25.4,140/25.4))
fig.subplots_adjust(left=.136,right=.96,top=.847,bottom=.145,wspace=.55,hspace=.78)
green="#006C66"
blue="#39539B"
orange="#A25121"
grey="#9BAFB8"
out=[]
def axis(ax,letter,title):
    ax.text(-.335,1.29,letter,transform=ax.transAxes,fontsize=10,weight="bold",va="center")
    ax.text(-.23,1.29,title,transform=ax.transAxes,fontsize=8.25,weight="bold",va="center")
    ax.tick_params(axis="y",pad=5)
    ax.set_yticks([3,2,1,0],labels)
    ax.set_ylim(-.5,3.5)
    ax.set_axisbelow(True)
    if letter!="c":
        ax.grid(axis="x",color=light,lw=.55)

a,b,c,d=grid.flat
axis(a,"a","各组目标策略的交易进度")
axis(b,"b","相对同组固定分步的净增益")
axis(c,"c","按客户模型分组的严格完成率")
axis(d,"d","各策略成功客户的并集")
def key(ax,x,color,marker,lab):
    ax.plot(x,1.116,marker=marker,ms=4,color=color,transform=ax.transAxes,clip_on=False)
    ax.text(x+.048,1.116,lab,va="center",transform=ax.transAxes,color=muted,fontsize=6.65)

key(a,-.12,grey,"s","候选命中")
key(a,.285,blue,"D","准确披露")
key(a,.69,green,"o","完成")
key(b,.01,green,"o","按客户配对的差值与 95% 自举区间")
key(c,-.05,green,"o","Gemma 2 9B")
key(c,.53,orange,"D","Mistral 7B")
key(d,-.12,blue,"s","有票据的策略")
key(d,.48,green,"o","另含普通基线")
max_size=55
bound=5
for j,(cohort,(stats,block)) in enumerate(zip(cohorts,panels)):
    n=stats["n"]
    arm=stats["target"]
    s=stats["arms"][arm]
    y=3-j
    def save(metric,count,total):
        out.append([cohort,arm,metric,count,total,100*count/total,"",""])
        return 100*count/total
    pool=save("pool",s["pool_exact_users"],n)
    seen=save("disclosure",s["exact_disclosed_users"],n)
    won=save("strict",s["strict"],n)
    assert pool>=seen>=won
    a.plot([won,pool],[y,y],color=grey,lw=1.2,zorder=1)
    for x,col,shape in [(pool,grey,"s"),(seen,blue,"D"),(won,green,"o")]:
        a.scatter(x,y,s=27,marker=shape,c=col,edgecolors="white",lw=.45,zorder=3)
    pair=stats["pairs"]["fixed"+arm[1:]]["strict"]
    avg,lo,hi=pair["delta_pp"]
    b.plot([lo,hi],[y,y],lw=1.7,color=green,solid_capstyle="round")
    b.scatter(avg,y,c=green,edgecolor="white",s=28,lw=.45,zorder=3)
    bound=max(bound,abs(lo),abs(hi))
    out.append([cohort,arm,"vs_fixed_pp","",n,avg,lo,hi])
    for tag,off,color,shape in [("gemma2:9b",.135,green,"o"),("mistral:7b",-.135,orange,"D")]:
        z=stats["strata"]["model/"+tag][arm]
        x=save("strict_"+tag,z["strict"],z["n"])
        c.scatter(x,y+off,c=color,s=20,marker=shape,zorder=3)
        c.text(x+2,y+off,str(z["strict"])+"/"+str(z["n"]),va="center",color=color,fontsize=6.35)
        max_size=max(max_size,x+16,pool+3)
    limit=block["envelope"]["overall"]
    g=save("guarded_union",limit["guarded_strict"],n)
    any_arm=save("union_all",limit["all_strict"],n)
    max_size=max(max_size,any_arm+4)
    d.plot([g,any_arm],[y,y],lw=1.2,color=grey)
    d.scatter(g,y,marker="s",s=25,c=blue,edgecolor="white",lw=.45,zorder=3)
    d.scatter(any_arm,y,s=27,c=green,edgecolor="white",lw=.45,zorder=3)

for ax,label in [(a,"占本组全部客户的比例（%）"),(c,"占对应模型客户的比例（%）"),(d,"至少一种策略完成的客户比例（%）")]:
    ax.set_xlim(-2,10*np.ceil(max_size/10))
    ax.set_xlabel(label)
    ax.set_xticks(np.arange(0,ax.get_xlim()[1]+1,10))
bound=5*np.ceil((bound+1)/5)
b.set(xlim=(-bound,bound),xlabel="目标策略减固定分步（百分点）")
b.xaxis.set_major_locator(MaxNLocator(nbins=5,symmetric=True,steps=[1,2,4,5,10]))
b.axvline(0,color=grey,lw=.8)
d.axvline(40,color=orange,ls=(0,(3,3)),lw=.9)
fig.text(.026,.029,"四组分别有 54、168、96 和 96 人。虚线为 40% 目标。并集允许事后选取已运行的整条路径，只用于估计覆盖上限。",fontsize=6.55,color=muted)
with (root/"opportunity.csv").open("w",encoding="utf-8",newline="") as fh:
    w=csv.writer(fh)
    w.writerow(["panel","arm","metric","count","n","estimate","lower","upper"])
    w.writerows(out)
fig.canvas.draw()
if require_matplotlib_panel_alignment:
    require_matplotlib_panel_alignment(fig,json_out=root/"opportunity_alignment.json",
                                      tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
for kind in ("pdf","svg","png"):
    fig.savefig(root/("opportunity."+kind),dpi=300,facecolor="white")
plt.close(fig)
svg=root/"opportunity.svg"
svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines())+"\n",encoding="utf-8")
