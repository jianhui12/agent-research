"""渲染 Markdown 版论文中文大纲。Windows 字体及 ReportLab。"""
import re
import sys
from xml.sax.saxutils import escape
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor as color
from reportlab.pdfbase import pdfmetrics as pm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/"docs"/"DAV_recur_outline.md"
for name,file in (("ZH","msyh.ttc"),("ZHB","msyhbd.ttc")):
    pm.registerFont(TTFont(name,"C:/Windows/Fonts/"+file,subfontIndex=0))
pm.registerFontFamily("ZH",normal="ZH",bold="ZHB",italic="ZH",boldItalic="ZHB")
W,H=A4
LEFT=46
WIDTH=W-2*LEFT
DARK="#142D3F"
BASE="#233E50"
MUTED="#486478"
JADE="#006A61"
PALE="#E9F4F2"
TINT="#F1F5F7"
doc=SRC.read_text(encoding="utf-8").strip().split("\n\n---\n\n")
OUT=Path(sys.argv[1])
OUT.parent.mkdir(exist_ok=True,parents=True)
cv=Canvas(str(OUT),pagesize=A4,pageCompression=1)
cv.setTitle("有限核实预算下智能体动态重授权的最优调度与风险边界｜论文中文大纲")
cv.setAuthor("DAV 研究记录")


def label(x,y,t,size=10,ink=DARK,bold=False,right=False):
    cv.setFillColor(color(ink))
    cv.setFont("ZHB" if bold else "ZH",size)
    (cv.drawRightString if right else cv.drawString)(x,y,t)


def line(y):
    cv.setLineWidth(.6)
    cv.setStrokeColor(color("#CCDCE1"))
    cv.line(LEFT,y,W-LEFT,y)


def fmt(text):
    s=escape(text)
    s=re.sub(r"\*\*(.*?)\*\*",r'<b><font color="#163D4B">\1</font></b>',s)
    s=re.sub(r"\[([^\]]+)\]\((https://[^)]+)\)",r'<a href="\2" color="#006A61">\1</a>',s)
    return re.sub(r"\[([^\]]+)\]\([^)]+\)",r'\1',s)


def para(text,width,size,ink=BASE):
    return Paragraph(fmt(text),ParagraphStyle("text",fontName="ZH",fontSize=size,leading=1.61*size,
                  wordWrap="CJK",textColor=color(ink),splitLongWords=1,spaceBefore=0,spaceAfter=0))


def page(source,size,draw):
    y=H-71
    for elem in source.strip().split("\n\n"):
        elem=elem.strip()
        if elem.startswith("#"):
            head=elem.startswith("# ")
            s=elem.lstrip("# ")
            fs=min(19 if head else 14, WIDTH/pm.stringWidth(s,"ZHB",1))
            if draw:
                label(LEFT,y-fs,s,fs,DARK if head else JADE,True)
            y-=fs+10
        elif elem.startswith("|"):
            rows=[ln.strip("|").split("|") for ln in elem.splitlines() if not ln.startswith("|---")]
            for i,row in enumerate(rows):
                if len(row)==9:
                    sizes=[116]+[(WIDTH-116)/8]*8
                elif len(row)==4:
                    sizes=[WIDTH*.34,WIDTH*.22,WIDTH*.22,WIDTH*.22]
                else:
                    sizes=[WIDTH*.345,WIDTH*.262,WIDTH*.393]
                ts=[para(v,w-12,9.2,"#FFFFFF" if i==0 else DARK) for v,w in zip(row,sizes,strict=True)]
                hs=[t.wrap(w-12,700)[1] for t,w in zip(ts,sizes)]
                h=max(hs)+8
                y-=h
                if draw:
                    cv.setFillColor(color(DARK if i==0 else (TINT if i%2 else "#E6EFF2")))
                    cv.rect(LEFT,y,WIDTH,h,stroke=0,fill=1)
                    x=LEFT
                    for t,w,hh in zip(ts,sizes,hs):
                        t.drawOn(cv,x+6,y+(h-hh)/2+.6)
                        x+=w
            y-=12
        else:
            block=elem.startswith("> ")
            text=elem[2:] if block else elem
            pad=13 if block else 0
            p=para(text,WIDTH-2*pad,size,JADE if block else BASE)
            hh=p.wrap(WIDTH-2*pad,H)[1]
            y-=hh+(16 if block else 0)
            if draw:
                if block:
                    cv.setFillColor(color(PALE))
                    cv.rect(LEFT,y,WIDTH,hh+16,stroke=0,fill=1)
                    cv.setFillColor(color(JADE))
                    cv.rect(LEFT,y,2.2,hh+16,stroke=0,fill=1)
                p.drawOn(cv,LEFT+pad,y+(8 if block else 0))
            y-=10
    return y


titles=["论文主张与问题","方法与可达性","失效边界与实验","双模型与讨论","证据安排与文献"]
sizes=[11.4,11.2,11.,10.8,10.6,10.4,10.2,10.,9.8,9.6]
for index,source in enumerate(doc):
    label(LEFT,H-38,"DAV     /     论文中文大纲",10,JADE,True)
    label(W-LEFT,H-38,titles[index],9,MUTED,False,True)
    line(H-50)
    chosen=next(s for s in sizes if page(source,s,False)>=53)
    bottom=page(source,chosen,True)
    print(index+1,chosen,round(bottom,1))
    line(47)
    label(LEFT,29,"动态重授权研究     /     v0.11.124 起",8.6,MUTED)
    label(W-LEFT,29,f"{index+1:02d}    /    {len(doc):02d}",8.6,MUTED,True,True)
    cv.showPage()
cv.save()
