"""Generate the paper figures from the published aggregates (Matplotlib, NumPy and Pillow)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, INK, MUTED, GRID = "#0072B2", "#C55310", "#162D3B", "#506371", "#DCE4E8"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.2,"axes.titlesize":9.3,
                     "axes.labelsize":8.3,"axes.labelcolor":INK,"axes.edgecolor":"#8B9BA4",
                     "axes.spines.top":False,"axes.spines.right":False,"text.color":INK,
                     "xtick.color":MUTED,"ytick.color":INK,"xtick.labelsize":7.8,"ytick.labelsize":8,
                     "pdf.fonttype":42,"svg.fonttype":"none","axes.axisbelow":True,"savefig.facecolor":"white"})


def heading(ax, letter, title):
    ax.set_title(f"{letter}   {title}",loc="left",fontweight="bold",pad=10)


def save(fig, folder, stem):
    fig.savefig(folder/(stem+".pdf"),metadata={"CreationDate":None,"ModDate":None})
    fig.savefig(folder/(stem+".png"),dpi=320)
    plt.close(fig)


def dataset(info, base, folder):
    fig=plt.figure(figsize=(7.45,4.42))
    gs=fig.add_gridspec(2,2,left=.103,right=.98,top=.93,bottom=.15,
                        height_ratios=[1.31,1],width_ratios=[1,1.08],wspace=.30,hspace=.68)
    ax=fig.add_subplot(gs[0,:])
    heading(ax,"A","Four observed frames and the one-second target")
    with Image.open(base/"entry-example.jpg") as im:
        ax.imshow(np.asarray(im))
        width=im.width
    ax.set_axis_off()
    sample=info["example"]
    for j in range(5):
        x=(68+j*143)/width
        label=f"t{j-3:+d}" if j!=3 else "t"
        ax.text(x,-.09,f"{label}  ·  {sample['t']+j-3} s",transform=ax.transAxes,
                ha="center",va="top",fontweight="bold" if j==4 else "normal",color=ORANGE if j==4 else MUTED)
    ax=fig.add_subplot(gs[1,0])
    heading(ax,"B","Initial views and actions")
    modes=["original_mild","geometry_checked_edge_sweeps_v1","level_boundary_start_v1"]
    recipes={(r["policy"],r["action"]):r["n"] for r in info["recipes"]}
    y=np.arange(3)
    mild=np.array([recipes.get((m,"original_mild"),0) for m in modes])
    sweep=np.array([recipes.get((m,"sweep"),0) for m in modes])
    ax.barh(y,mild,height=.47,color="#A8CADA",label="Mild")
    ax.barh(y,sweep,left=mild,height=.47,color=BLUE,label="Sweep")
    for i,total in enumerate(mild+sweep):
        ax.text(total+11,i,str(total),va="center",fontsize=8)
    ax.set_yticks(y,["Pilot","Broad","Boundary"])
    ax.invert_yaxis(); ax.set_xlim(0,610); ax.set_xticks([0,200,400,600])
    ax.grid(axis="x",color=GRID,linewidth=.55); ax.set_xlabel("Trajectories")
    ax.legend(loc="upper right",bbox_to_anchor=(1.02,1.13),frameon=False,ncol=2,columnspacing=.8,handlelength=1,fontsize=7)
    ax=fig.add_subplot(gs[1,1]);heading(ax,"C","Support by partition");ax.set_axis_off()
    groups=info["groups"]
    xs=[0,.43,.70,.99]; headers=["Partition","Windows","Entry","Exit"]
    for x,txt in zip(xs,headers):
        ax.text(x,.91,txt,ha="left" if x==0 else "right",fontweight="bold",transform=ax.transAxes)
    for i,name in enumerate(("train","validation","test")):
        g=groups[name]; y=.69-i*.26
        vals=[name.title(),f"{g['windows']:,}",g['entry'],g['exit']]
        for x,val in zip(xs,vals):
            ax.text(x,y,str(val),ha="left" if x==0 else "right",va="center",transform=ax.transAxes)
    ax.plot([0,1],[.82,.82],transform=ax.transAxes,color=GRID,lw=.8)
    ax.plot([0,1],[.04,.04],transform=ax.transAxes,color=GRID,lw=.8)
    fig.text(.07,.035,f"Episode {sample['episode']:06d}. Cyan ring marks the projected lesion reference point when visible.",fontsize=7.5,color=MUTED)
    save(fig,folder,"fig1-dataset")


def features(info, folder):
    rows=[("copy_last","Copy last"),("linear","Linear"),("gru","Temporal GRU"),("transformer","Temporal Transformer"),
          ("self","Self-only adapter"),("spatial","5 × 5 spatial attention"),("dino_wm","DINO-WM")]
    f=info["features"];base=f["copy_last"]
    fig,axes=plt.subplots(1,2,figsize=(7.45,3.92),gridspec_kw={"width_ratios":[1,1.15]})
    fig.subplots_adjust(left=.242,right=.976,top=.83,bottom=.22,wspace=.28)
    names=[label for _,label in rows]
    for ax in axes:
        ax.set_ylim(len(rows)-.40,-.65);ax.set_yticks(range(len(rows)))
        ax.tick_params(axis="y",length=0,pad=6)
        ax.grid(axis="x",lw=.55,color=GRID);ax.spines["left"].set_visible(False)
        ax.axvline(0,lw=.8,color="#8797A1")
        ax.set_xlabel("Cosine gain (×10⁻³)")
    ax,b=axes;ax.set_yticklabels(names);b.tick_params(labelleft=False)
    heading(ax,"A","All optical patches"); heading(b,"B","Lesion and motion subsets")
    for i,(key,_) in enumerate(rows):
        e=f[key]["delta_copy_by_pose"];lo,hi=np.array(e["ci95"])*1000;mu=e["mean"]*1000
        color=BLUE if key=="dino_wm" else INK
        ax.errorbar(mu,i,xerr=[[mu-lo],[hi-mu]],fmt="o",ms=4.6,elinewidth=1.2,capsize=2.2,color=color)
        v=[(f[key][s]-base[s])*1000 for s in ("site","high")]
        b.plot(v,[i,i],lw=.9,color="#A4B2B9")
        b.plot(v[0],i,marker="o",ms=5,mec=BLUE,mfc="white",mew=1.25)
        b.plot(v[1],i,marker="D",ms=4.4,color=ORANGE)
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xlim(-.14,2.6);ax.set_xticks([0,1,2]);b.set_xlim(-.28,6.35);b.set_xticks([0,2,4,6])
    b.legend(handles=[Line2D([],[],marker="o",mfc="white",mec=BLUE,ls="none",label="Lesion vicinity"),
                      Line2D([],[],marker="D",color=ORANGE,ls="none",label="High translation")],
             loc="lower left",bbox_to_anchor=(-.04,1.105),frameon=False,ncol=2,columnspacing=.6,handletextpad=.25,fontsize=7)
    fig.text(.045,.055,"Gain over copy-last. A  Start-level paired 95% bootstrap intervals.    B  Pooled patch means.",fontsize=7.1,color=MUTED)
    save(fig,folder,"fig2-feature-forecast")


def lesions(info,folder):
    rows=[("transformer","Temporal Transformer"),("spatial","5 × 5 spatial attention"),("dino_wm","DINO-WM"),
          ("static","Single-frame head"),("tracking","Tracking GRU"),("true_future","True future + probe")]
    fig,axes=plt.subplots(1,3,figsize=(7.45,3.75),gridspec_kw={"width_ratios":[1.26,.78,1.14]})
    fig.subplots_adjust(left=.232,right=.988,bottom=.23,top=.78,wspace=.30)
    direction,location,event=axes
    heading(direction,"A","Motion direction");heading(location,"B","Location");heading(event,"C","Boundary events")
    for ax in axes:
        ax.set_ylim(len(rows)-.5,-1.10);ax.set_yticks(range(len(rows)))
        ax.tick_params(axis="y",length=0,pad=7);ax.spines["left"].set_visible(False)
        ax.grid(axis="x",color=GRID,lw=.6);ax.axhline(4.5,color=GRID,lw=.75)
    direction.set_yticklabels([label for _,label in rows]);direction.get_yticklabels()[4].set_weight("bold")
    location.tick_params(labelleft=False);event.tick_params(labelleft=False)
    direction.set_xlim(-3,102);direction.set_xticks([0,25,50,75,100]);direction.set_xlabel("Correct direction (%)")
    location.set_xlim(0,7);location.set_xticks([0,3,6]);location.set_xlabel("Median error\n(% of field diameter)")
    event.set_axis_off();event.set_xlim(0,1)
    for x,head in [(0.22,"Entry"),(.75,"Exit")]:
        event.text(x,-.83,head,ha="center",va="center",fontsize=8,fontweight="semibold")
    for i,(key,_) in enumerate(rows):
        result=info["tasks"][key]
        for j,(kind,marker,color) in enumerate([("after_observed_turn","o",BLUE),("during_forecast_turn","D",ORANGE)]):
            counts=result["turns"][kind]
            direction.plot(100*counts["correct"]/counts["n"],i+(-.13 if j==0 else .13),marker=marker,color=color,ms=4.7)
        location.plot(result["median_error"],i,"o",ms=4.8,color=INK)
        for x,kind in [(0.22,"entry"),(.75,"exit")]:
            ev=result[kind]
            event.text(x,i,f"{ev['tp']} / {ev['fp']}",ha="center",va="center",fontsize=8.7)
    event.text(.5,-.085,"Hits / false alarms",transform=event.transAxes,ha="center",color=INK,fontsize=8.2)
    handles=[Line2D([],[],ls="none",marker=m,color=c,label=l,ms=5)
             for m,c,l in [("o",BLUE,"After observed turn (n = 48)"),("D",ORANGE,"During forecast turn (n = 76)")]]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.56,.997),frameon=False,ncol=2,fontsize=8,handletextpad=.3)
    fig.text(.035,.035,"Location: 1,503 visible targets. Boundary events: 7 entries and 11 exits in 2,210 test windows.",fontsize=7.4,color=MUTED)
    save(fig,folder,"fig3-lesion-outcomes")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"data")
    p.add_argument("--out",type=Path,default=ROOT/"figures")
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    info=json.loads((a.data/"metrics.json").read_text())
    dataset(info,a.data,a.out);features(info,a.out);lesions(info,a.out)
