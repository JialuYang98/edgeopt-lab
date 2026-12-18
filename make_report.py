import argparse, io, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from edgeopt.instance import generate

ROOT=Path(__file__).resolve().parent
NAVY="#18283B"; TEAL="#087E86"; OLIVE="#738E49"; AMBER="#C27A30"; GRAY="#5C6B78"; LIGHT="#F0F4F7"; LINE="#DCE3E8"; DARK="#263847"
COLORS={"extensive_form":NAVY,"cold":"#8495A5","random_seed":"#A9B4BE","greedy_seed":TEAL,"ml_seed":AMBER}
LABELS={"extensive_form":"Extensive form","cold":"Cold Benders","random_seed":"Random seed","greedy_seed":"Greedy seed","ml_seed":"ML seed"}

def fig_img(fig):
    b=io.BytesIO();fig.savefig(b,format="png",dpi=190,bbox_inches="tight",pad_inches=.10,facecolor="white")
    plt.close(fig);b.seek(0);return ImageReader(b)

def plot_network(pr):
    ins=generate(1000,9,17,5)
    opened=pr[pr.instance_seed==1000].sort_values("site").oracle_open.to_numpy().astype(bool)
    fig,ax=plt.subplots(figsize=(6.5,3.35))
    for i,j in zip(*np.where(ins.allowed & opened[None,:])):
        ax.plot([ins.zones[i,0],ins.sites[j,0]],[ins.zones[i,1],ins.sites[j,1]],color="#DAE7EA",lw=.65,zorder=1)
    ax.scatter(ins.zones[:,0],ins.zones[:,1],s=32+7*ins.demand.mean(axis=0),c="#ABBBCB",ec="white",lw=.8,zorder=2,label="Demand zone")
    ax.scatter(ins.sites[~opened,0],ins.sites[~opened,1],marker="s",s=95,c="white",edgecolor="#A7B1BA",lw=1.4,zorder=3,label="Inactive candidate")
    ax.scatter(ins.sites[opened,0],ins.sites[opened,1],marker="s",s=102,c=TEAL,edgecolor="white",lw=1,zorder=4,label="Activated edge site")
    ax.set_xlim(-.04,1.04);ax.set_ylim(-.04,1.04);ax.set_aspect("equal")
    ax.set_xlabel("Normalized x");ax.set_ylabel("Normalized y")
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.18)
    ax.legend(loc="center left",bbox_to_anchor=(1.04,.50),frameon=False,fontsize=9)
    return fig_img(fig)

def plot_results(summary,quality,meta):
    fig,axs=plt.subplots(1,2,figsize=(7.7,2.8),gridspec_kw={"width_ratios":[1.13,1]})
    order=["extensive_form","cold","random_seed","greedy_seed","ml_seed"]
    data=summary.set_index("method")
    y=np.arange(len(order));vals=[data.loc[k,"median_runtime_s"] for k in order]
    ax=axs[0];ax.barh(y,vals,color=[COLORS[k] for k in order],height=.58);ax.set_yticks(y,[LABELS[k] for k in order],fontsize=8.5);ax.invert_yaxis()
    ax.set_xlim(0,max(vals)*1.27);ax.set_xlabel("Median online runtime (s)",fontsize=9)
    for yi,v in zip(y,vals):ax.text(v+.009,yi,f"{v:.3f}",va="center",fontsize=9,color=DARK)
    select=["random_seed","greedy_seed","ml_seed"];q=quality.groupby("method").seed_regret_pct.median()
    ax=axs[1];v=[q[k] for k in select];y=np.arange(len(select));ax.barh(y,v,color=[COLORS[k] for k in select],height=.55)
    ax.set_yticks(y,[LABELS[k] for k in select],fontsize=8.5);ax.invert_yaxis();ax.set_xlim(0,max(v)*1.29)
    ax.set_xlabel("Median seed objective regret (%)",fontsize=9)
    for yi,val in zip(y,v):ax.text(val+.15,yi,f"{val:.2f}%",va="center",fontsize=9,color=DARK)
    for ax in axs:
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0);ax.grid(axis="x",alpha=.2);ax.set_axisbelow(True)
        ax.tick_params(axis="x",labelsize=8)
    fig.subplots_adjust(wspace=.63)
    return fig_img(fig)

def plot_stress(stress):
    fig,ax=plt.subplots(figsize=(7.4,2.6));ns=sorted(stress.candidate_sites.unique())
    order=["extensive_form","cold","random_seed","greedy_seed","ml_seed"];wid=.14
    for i,key in enumerate(order):
        df=stress[stress.method==key].sort_values("candidate_sites")
        bars=ax.bar(np.arange(len(ns))+(i-2)*wid,df.runtime_s,width=wid*.90,color=COLORS[key],label=LABELS[key])
        for b,status in zip(bars,df.status):
            if status!="optimal":b.set_hatch("///");b.set_edgecolor("#553B25")
    ax.axhline(12,color="#A56F50",ls="--",lw=1.1)
    ax.set_ylabel("Runtime (s)",fontsize=9);ax.set_xticks(np.arange(len(ns)),[str(n)+" sites" for n in ns])
    ax.spines[["top","right"]].set_visible(False);ax.set_axisbelow(True);ax.grid(axis="y",alpha=.2)
    ax.legend(ncol=3,fontsize=8,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.25))
    return fig_img(fig)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--out",default=str(ROOT/"EdgeOpt_Research_Brief.pdf"));args=ap.parse_args()
    res=ROOT/"results";s=pd.read_csv(res/"summary.csv");q=pd.read_csv(res/"seed_quality.csv");b=pd.read_csv(res/"benchmark.csv");pr=pd.read_csv(res/"test_predictions.csv");st=pd.read_csv(res/"stress.csv");meta=json.loads((res/"metadata.json").read_text())
    pivot=b.pivot(index="seed",columns="method",values="runtime_s")
    reduction=100*(1-pivot.ml_seed/pivot.cold).median();greedy_reduction=100*(1-pivot.greedy_seed/pivot.cold).median()
    C=canvas.Canvas(args.out,pagesize=letter);W,H=letter
    def color(h):return HexColor(h)
    def para(x,y,w,txt,size=10.7,leading=None,bold=False,col=DARK):
        p=Paragraph(txt,ParagraphStyle("p",fontName="Helvetica-Bold" if bold else "Helvetica",fontSize=size,leading=leading or size*1.38,textColor=color(col),spaceAfter=0))
        _,hh=p.wrap(w,1000);p.drawOn(C,x,y-hh);return y-hh
    def line(x1,y1,x2,y2,cl=LINE):
        C.setStrokeColor(color(cl));C.setLineWidth(.7);C.line(x1,y1,x2,y2)
    def text(x,y,t,size=10,font="Helvetica",cl=DARK):
        C.setFont(font,size);C.setFillColor(color(cl));C.drawString(x,y,t)
    def header(page,topic):
        C.setFillColor(color(NAVY));C.rect(0,H-8,W,8,fill=1,stroke=0)
        text(38,H-34,"EDGEOPT LAB",10,"Helvetica-Bold",TEAL)
        C.setFont("Helvetica",9);C.setFillColor(color(GRAY));C.drawRightString(W-38,H-34,topic)
        line(38,38,W-38,38);text(38,23,"Research prototype  |  Synthetic workload data  |  Reproducible Python benchmark",8,"Helvetica",GRAY)
        C.setFont("Helvetica",8);C.setFillColor(color(GRAY));C.drawRightString(W-38,23,f"{page} / 3")
    def box(x,y,w,h,title,body,fill=LIGHT,accent=TEAL):
        C.setFillColor(color(fill));C.roundRect(x,y-h,w,h,7,fill=1,stroke=0)
        C.setFillColor(color(accent));C.rect(x,y-h,3,h,fill=1,stroke=0)
        para(x+12,y-11,w-22,title,11.5,13.5,True,accent)
        para(x+12,y-30,w-22,body,9.7,13.2,False,DARK)
    def heading(x,y,str_):
        return para(x,y,536,str_,15.5,19,True,NAVY)
    # Page 1
    header(1,"RESEARCH DESIGN")
    y=para(38,738,536,"Learning-guided stochastic optimization<br/>for XR edge provisioning",26,29,True,NAVY)
    y=para(38,y-10,536,"An exact decomposition benchmark with supervised decision prediction and bounded research-agent tools.",12,16,False,GRAY)
    box(38,y-13,261,78,"Stage 1 | Plan","Choose edge server activations before scenario demand is observed.")
    box(311,y-13,263,78,"Stage 2 | Operate","Route workload to activated, eligible sites; use penalized fallback if capacity or modeled latency prevents edge service.",accent=AMBER)
    y-=106
    y=heading(38,y,"Problem and assumptions")
    y=para(38,y-5,536,"Minimize activation cost plus expected assignment and fallback costs. Capacity is scenario-specific in usage; the installed capacity is fixed by the binary design. Eligible links satisfy an assumed 18 ms modeled latency limit. All costs are normalized; fallback is <b>not</b> deadline-compliant service.",10.8,14.5)
    img=plot_network(pr);C.drawImage(img,38,y-182,width=536,height=178,preserveAspectRatio=True,anchor="c",mask="auto")
    y-=191
    y=para(38,y,536,"Illustrative held-out instance 1000 (9 candidates, 17 demand zones). Zone size follows mean demand; faint lines indicate eligible links to optimal active sites, not measured traffic.",9.1,12.4,False,GRAY)
    y=heading(38,y-13,"Research design")
    y=para(38,y-4,536,"Train a random forest on optimal site decisions from 60 independent MILP instances. Use its predicted design to initialize Benders with valid LP-dual cuts; compare against cold, random and greedy initialization. An independent extensive-form MILP verifies the objective.",10.7,14.5)
    y=para(38,y-8,536,"<b>Key property:</b> learned predictions never fix variables or remove feasible solutions. Benders still uses valid master lower bounds and feasible evaluated designs as upper bounds.",10.3,14)
    C.showPage()
    # Page 2
    header(2,"HELD-OUT BENCHMARK")
    y=para(38,738,536,"Better predictions did not mean faster solves" if reduction<=0 else "Learning-guided seeds: prediction and solve time",23.3,27,True,NAVY)
    y=para(38,y-7,536,"18 disjoint held-out instances | 9, 11 and 13 candidate sites | 5-7 scenarios",11.4,15,False,GRAY)
    metrics=meta["classification_metrics"]; count=meta["test_instances"]
    allopt=int(b[b.method!="extensive_form"].groupby("seed").status.apply(lambda v:(v=="optimal").all()).sum())
    cards=[(f"{allopt} / {count}","All Benders variants certified optimal on each indicated main test instance."),
           (f'{metrics["predicted_open"]["f1"]:.3f}',f'ML F1 score; greedy {metrics["greedy_open"]["f1"]:.3f} and random {metrics["random_open"]["f1"]:.3f}.'),
           (f"{reduction:+.2f}%","Paired median runtime improvement for ML vs cold"+(" (a slowdown)." if reduction<0 else "."))]
    for i,(v,cap) in enumerate(cards):
        x=38+i*181;C.setFillColor(color(LIGHT));C.roundRect(x,y-92,174,79,6,fill=1,stroke=0)
        text(x+10,y-40,v.replace("−","-"),23,"Helvetica-Bold",AMBER if i==2 else TEAL)
        para(x+10,y-47,154,cap,9.1,12)
    y-=108
    C.drawImage(plot_results(s,q,meta),38,y-190,width=536,height=188,preserveAspectRatio=True,anchor="c",mask="auto")
    y-=201
    y=para(38,y,536,f'Online runtime includes seed generation and recourse evaluations, but excludes offline training ({meta["training_wall_time_s"]:.2f} s including label generation; model fit {meta["model_fit_s"]:.2f} s). Objective regret compares an initial seed against its independent MILP optimum.',9.1,12.2,False,GRAY)
    y=heading(38,y-15,"Exact solution and algorithm effort")
    heads=["Method","Optimal","Median iter.","Mean LP solves","Median time"]
    widths=[145,75,95,112,109];xx=np.cumsum([38]+widths[:-1]).tolist()
    C.setFillColor(color(NAVY));C.rect(38,y-20,536,19,fill=1,stroke=0)
    for x,h in zip(xx,heads):text(x+6,y-14,h,9,"Helvetica-Bold","#FFFFFF")
    y-=20
    for k in ["extensive_form","cold","random_seed","greedy_seed","ml_seed"]:
        r=s.set_index("method").loc[k];h=19
        if k in ["greedy_seed","ml_seed"]:
            C.setFillColor(color(LIGHT));C.rect(38,y-h,536,h,fill=1,stroke=0)
        vals=[LABELS[k],f"{int(r.optimal)}/{int(r.instances)}","-" if pd.isna(r.median_iterations) else f"{r.median_iterations:g}",
            "-" if pd.isna(r.mean_recourse_solves) else f"{r.mean_recourse_solves:.2f}",f"{r.median_runtime_s:.3f} s"]
        for x,val in zip(xx,vals):text(x+6,y-13,val,9.2,"Helvetica-Bold" if k=="ml_seed" else "Helvetica")
        line(38,y-h,574,y-h);y-=h
    medq=q.groupby("method").seed_regret_pct.median()
    faster=int((pivot.ml_seed<pivot.cold).sum())
    faster_oracle=s.set_index("method").median_runtime_s.idxmin()=="extensive_form"
    y=para(38,y-12,536,f"<b>Interpretation.</b> Greedy and ML median seed regret were {medq.greedy_seed:.2f}% and {medq.ml_seed:.2f}%. Greedy paired median runtime improvement was {greedy_reduction:+.2f}%. ML was faster than cold in {faster}/{count} instances. "+("The direct extensive-form solve had the lowest median runtime. " if faster_oracle else "")+"Better site classification does not guarantee informative cuts, lower seed cost, or fewer master iterations.",10.1,13.8)
    C.showPage()
    # Page 3
    header(3,"SCALE PILOT & RESEARCH TOOLING")
    y=para(38,738,536,"Scaling pilot and agent interface",24,28,True,NAVY)
    y=para(38,y-7,536,"Three larger out-of-training-range instances: 16, 20 and 24 sites. Nominal solver budget: 12 seconds per method; LP evaluation may slightly overrun it.",11.1,15)
    C.drawImage(plot_stress(st),38,y-158,width=536,height=156,preserveAspectRatio=True,anchor="c",mask="auto")
    y-=169
    largest=st[st.candidate_sites==st.candidate_sites.max()].set_index("method")
    y=para(38,y,536,f'Hatched bars indicate a time limit rather than an optimality certificate. For the {int(st.candidate_sites.max())}-site instance, greedy and ML certified gaps were <b>{largest.loc["greedy_seed","gap_pct"]:.3f}%</b> and <b>{largest.loc["ml_seed","gap_pct"]:.3f}%</b>; incumbent regrets versus the oracle were {largest.loc["greedy_seed","oracle_regret_pct"]:.3f}% and {largest.loc["ml_seed","oracle_regret_pct"]:.3f}%. Three instances are a descriptive pilot, not statistical evidence.',9.8,13.3,False,GRAY)
    y=heading(38,y-13,"Agentic research tooling")
    y=para(38,y-4,536,"A controlled research assistant can query the benchmark, inspect a reproducible instance, and invoke a named solver. Evidence is returned as structured JSON for grounded reasoning.",10.3,14)
    labels=[("Research question","Optional LLM"),("Validated tools","Inspect / Solve / Compare"),("Evidence trace","Status / bounds / results")]
    for i,(a,bb) in enumerate(labels):
        x=38+i*181
        C.setFillColor(color(LIGHT));C.roundRect(x,y-71,174,61,6,fill=1,stroke=0)
        para(x+10,y-18,154,a,10.6,13,True,TEAL)
        para(x+10,y-36,154,bb,9.3,12)
    y-=82
    y=para(38,y,536,"<b>Verification:</b> seven automated tests passed, covering cut validity, exact solver agreement, exhaustive enumeration, ML seed safety, reproducibility and mock tool-call orchestration. An offline deterministic demo ran. No live LLM or actual XR hardware has been tested.",10,13.5)
    y=heading(38,y-13,"Next research steps")
    y=para(38,y-4,536,"1. Replace independent site classification with cost-aware or decision-focused learning.<br/>2. Predict cut usefulness using dual information, with matched computational budgets.<br/>3. Validate on real or public network workloads and repeat runtime measurements.<br/>4. Evaluate live agent tool selection and numerical faithfulness on held-out questions.",10.1,13.4)
    y=heading(38,y-12,"Reproduce")
    C.setFillColor(color(NAVY));C.roundRect(38,y-56,536,53,5,fill=1,stroke=0)
    text(49,y-17,"python -m unittest discover -s tests -v",9.8,"Courier","#FFFFFF")
    text(49,y-31,"python benchmark.py --out results",9.8,"Courier","#FFFFFF")
    text(49,y-45,"python stress.py --out results --limit 12",9.8,"Courier","#FFFFFF")
    C.showPage();C.save()
if __name__=="__main__":main()
