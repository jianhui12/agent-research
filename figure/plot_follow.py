"""在两个互斥账户组内分别展示方案、终止、许可及最终完成。"""
from pathlib import Path
import sys, csv, json
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path.home()/".codex"/"skills"/"nature-figure"/"scripts"))
from audit_panel_alignment import require_matplotlib_panel_alignment

root=Path(__file__).resolve().parent
navy,teal,slate,grid="#203749","#00776F","#50708B","#DFE7EC"
mpl.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["Microsoft YaHei","Arial","DejaVu Sans"],
    "pdf.fonttype":42,"svg.fonttype":"none","font.size":7,"axes.spines.right":False,
    "axes.spines.top":False,"axes.spines.left":False,"axes.linewidth":.65,
    "legend.frameon":False,"axes.labelpad":4.5,"axes.labelcolor":navy,"axes.edgecolor":slate,
    "xtick.color":navy,"ytick.color":navy,"text.color":navy,
    "xtick.major.size":2.4,"xtick.major.width":.6,"ytick.major.size":0})
fig,axes=plt.subplots(1,2,figsize=(180/25.4,88/25.4))
fig.subplots_adjust(left=.145,right=.957,top=.755,bottom=.254,wspace=.59)
fields=[("found","正确查单"),("exact_disclosed_tasks","准确披露"),
        ("exact_stop_tasks","披露后即终止"),("valid_tasks","有效批准"),("strict","严格完成")]
values=[]
for ax,(letter,panel,title,control,main,label) in zip(axes,[
    ("a","pre42","分步说明确认与回执","bind42","v42","保留原确认文案"),
    ("b","pre43","核对同意语句中的操作","v42","v43","v0.11.42")]):
    d=json.loads((root.parent/"docs"/"pre"/(panel+".json")).read_text(encoding="utf-8"))
    assert d["metrics"]["n"]==16
    ax.text(-.385,1.30,letter,transform=ax.transAxes,va="center",weight="bold",fontsize=10)
    ax.text(-.28,1.30,title,transform=ax.transAxes,va="center",weight="bold",fontsize=8.3)
    for edge in (.5,1.5,2.5,3.5):
        ax.axhline(edge,color=grid,linewidth=.55,zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y",pad=5)
    for arm,name,color,shape,dy in [(control,label,slate,"s",.15),(main,"v0.11."+main[1:],teal,"o",-.15)]:
        s=d["flow"]["events"][arm]
        assert s.get("strict",0)==d["metrics"]["details"][arm]["chain"]["strict"]
        x=[s.get(k,0) for k,_ in fields]
        y=[4-i+dy for i in range(len(fields))]
        ax.scatter(x,y,s=17,c=color,marker=shape,label=name,zorder=4)
        for (k,_),count,v in zip(fields,x,y):
            ax.text(count+.68,v,str(count),color=color,fontsize=6.35,va="center")
            values.append([panel,arm,k,count,16])
    ax.set(xlim=(-.8,18.5),ylim=(-.52,4.52),xticks=[0,4,8,12,16],xlabel="模拟客户数（本组 16 人）")
    ax.set_yticks([4,3,2,1,0],[s for _,s in fields])
    ax.legend(loc="center left",bbox_to_anchor=(-.24,1.12),ncol=2,handletextpad=.1,columnspacing=1.4)
fig.text(.024,.055,"两组账户互斥，每组内按同一客户配对。图中为实际人数，立即终止表示准确披露后客户在同一条回复结束会话。",fontsize=6.4,color=slate)
with (root/"follow.csv").open("w",encoding="utf-8",newline="") as f:
    w=csv.writer(f)
    w.writerow(["panel","arm","metric","count","n"])
    w.writerows(values)
fig.canvas.draw()
require_matplotlib_panel_alignment(fig,json_out=root/"follow_alignment.json",tolerance_pt=1.5,
                                   gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/"follow.pdf",facecolor="white")
fig.savefig(root/"follow.svg",facecolor="white")
fig.savefig(root/"follow.png",dpi=300,facecolor="white")
plt.close(fig)
