"""Generate report-ready figures from saved experiment V2 and extraction results.

Run from the project root: python src/visualise_results.py
Requires pandas and matplotlib. No API calls or simulation runs.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "outputs" / "experiment_v2"
EVAL = ROOT / "outputs" / "extraction_evaluation"
FIGURES = ROOT / "outputs" / "figures"
MODELS = ["M1", "M2", "M3"]
COLORS = ["#64748b", "#067b83", "#3858a1"]
NAVY = "#182c44"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": "#a9b5c2",
    "text.color": NAVY, "axes.labelcolor": NAVY,
    "xtick.color": NAVY, "ytick.color": NAVY,
    "pdf.fonttype": 42, "savefig.facecolor": "white",
})


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    print(f"Saved {name}.png and .pdf")


def model_bars(ax, values, title, ylabel, fmt):
    values = np.asarray(values, dtype=float)
    bars = ax.bar(MODELS, values, color=COLORS, width=.58)
    ax.set_title(title, loc="left", pad=10)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, max(values.max() * 1.18, 1))
    ax.bar_label(bars, labels=[fmt(v) for v in values], padding=4, fontsize=9)
    ax.grid(axis="y", color="#dfe5eb", linewidth=.7)
    ax.set_axisbelow(True)


def framework():
    fig, ax = plt.subplots(figsize=(12, 6.2))
    ax.set(xlim=(0, 12), ylim=(0, 6.2))
    ax.axis("off")

    def box(x, y, w, h, title, body, color="#edf3f7"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04,rounding_size=.12",
                     facecolor=color, edgecolor="#9baebc", linewidth=1))
        ax.text(x+w/2,y+h*.69,title,ha="center",va="center",weight="bold",fontsize=10.5)
        ax.text(x+w/2,y+h*.31,body,ha="center",va="center",fontsize=9)
    def arrow(a,b):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle="-|>",mutation_scale=13,
                     color="#657d90",linewidth=1.3,shrinkA=3,shrinkB=3))
    def routed_arrow(points):
        # Draw the whole elbow as one path: no gaps at bends or clipped arrowheads.
        path = MplPath(points, [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1))
        ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=13,
                     color="#657d90", linewidth=1.3, capstyle="round",
                     joinstyle="round", clip_on=False, zorder=1))
    box(.2,4.2,2.25,1.25,"Structured data","8 SKUs · 36 months\nDemand, stock, costs")
    box(.2,2.15,2.25,1.25,"External documents","100 synthetic reports\nPublication dates")
    box(3.0,4.2,2.35,1.25,"Historical forecast","3-month moving average\nInventory position")
    box(3.0,2.15,2.35,1.25,"Temporal RAG","Date-filtered retrieval\nSentenceTransformer + FAISS","#e5f4f3")
    box(5.9,2.15,2.4,1.25,"LLM extraction","Type, direction, strength\nEvidence verification","#e5f4f3")
    box(5.9,.35,2.4,1.25,"Temporal KG","Historical risk signals\nNetworkX","#e8eefb")
    box(9.0,4.2,2.8,1.25,"Decision policy","Replenish / phase out / exit\nOne-month lead time")
    box(9.0,2.15,2.8,1.25,"Risk inputs","M1: none · M2: RAG–LLM\nM3: max(RAG, KG)","#e8eefb")
    box(9.0,.35,2.8,1.25,"Comparative evaluation","Profit, stockouts, holding cost\nValidation 2024 · Test 2025")
    arrow((2.45,4.825),(3,4.825))
    arrow((5.35,4.825),(9,4.825))
    arrow((2.45,2.775),(3,2.775))
    arrow((5.35,2.775),(5.9,2.775))
    arrow((8.3,2.775),(9,2.775))
    arrow((7.1,2.15),(7.1,1.6))
    # KG connects to risk inputs via a routed line (not the results box).
    routed_arrow([(8.34,.975),(8.65,.975),(8.65,2.47),(8.96,2.47)])
    arrow((10.4,3.4),(10.4,4.2))
    # Route decision-policy outputs around the risk-input box.
    routed_arrow([(11.84,4.825),(12.18,4.825),(12.18,.975),(11.84,.975)])
    ax.text(.2,5.94,"Lifecycle-aware inventory decision framework",fontsize=16,weight="bold")
    ax.text(.2,5.67,"All three models use the same rule-based policy and common synthetic demand.",fontsize=10)
    ax.text(.2,.05,"Ground truth is reserved for evaluation; it is not an input to the inventory policy.",fontsize=9,color="#536778")
    save(fig,"fig01_research_framework")


def performance(m):
    fig, axs = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    model_bars(axs[0],m.total_profit/1e6,"Total test profit","Monetary units (millions)",lambda x:f"{x:.4f}")
    model_bars(axs[1],m.fulfilment_rate_pct,"Demand fulfilment","Fulfilment (%)",lambda x:f"{x:.4f}%")
    axs[1].set_ylim(0,118)
    axs[1].set_yticks([0,25,50,75,100])
    fig.suptitle("Inventory performance · January–December 2025",weight="bold",fontsize=14)
    save(fig,"fig02_model_performance")


def tradeoff(m):
    fig,axs=plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    model_bars(axs[0],m.holding_cost,"Total holding cost","Monetary units",lambda v:f"{v:,.0f}")
    model_bars(axs[1],m.stockout_units,"Unfulfilled demand","Units",lambda v:f"{v:,.0f}")
    fig.suptitle("Holding cost–service trade-off · 2025 test",weight="bold",fontsize=14)
    save(fig,"fig03_holding_and_stockouts")


def sku_profit(s):
    p=s.pivot(index="sku_id",columns="model",values="profit").sort_index()
    d=p[["M2","M3"]].subtract(p.M1,axis=0)
    fig,ax=plt.subplots(figsize=(9,4.7),layout="constrained")
    y=np.arange(len(d))
    ax.barh(y-.17,d.M2,height=.30,color=COLORS[1],label="M2 − M1")
    ax.barh(y+.17,d.M3,height=.30,color=COLORS[2],label="M3 − M1")
    ax.axvline(0,color="#687785",lw=.9)
    ax.set_yticks(y,labels=d.index)
    ax.invert_yaxis()
    ax.set_xlabel("Profit difference (monetary units)")
    ax.set_title("SKU-level profit impact · 2025 test",loc="left",pad=12)
    lim=max(abs(d.to_numpy()).max(),1)
    ax.set_xlim(-1.26*lim,1.26*lim)
    ax.grid(axis="x",color="#dfe5eb",lw=.7)
    ax.set_axisbelow(True)
    for i,(a,b) in enumerate(d.to_numpy()):
        if np.isclose(a,b):
            ax.annotate(f"{a:+,.2f}" if abs(a)>1e-6 else "0.00",(a,i),
                        xytext=(5 if a>=0 else -5,0),textcoords="offset points",
                        ha="left" if a>=0 else "right",va="center",fontsize=9)
        else:
            for v,offset in ((a,-.17),(b,.17)):
                ax.annotate(f"{v:+,.2f}",(v,i+offset),xytext=(5 if v>=0 else -5,0),
                            textcoords="offset points",ha="left" if v>=0 else "right",va="center",fontsize=8)
    ax.legend(loc="lower right",frameon=False)
    save(fig,"fig04_sku_profit_differences")


def calibration(v,params):
    a=v.loc[v.stage.eq("external_weights")]
    p=a.pivot(index="cannibalisation_weight",columns="obsolescence_weight",values="total_profit").sort_index().sort_index(axis=1)
    fig,ax=plt.subplots(figsize=(7,5.3),layout="constrained")
    mat=p.to_numpy()/1000
    im=ax.imshow(mat,cmap="YlGnBu",aspect="equal")
    for i in range(len(p.index)):
        for j in range(len(p.columns)):
            ax.text(j,i,f"{mat[i,j]:.1f}",ha="center",va="center",
                    color="white" if im.norm(mat[i,j])>.58 else NAVY,fontsize=11)
    i=list(p.index).index(params["cannibalisation_weight"])
    j=list(p.columns).index(params["obsolescence_weight"])
    ax.add_patch(Rectangle((j-.49,i-.49),.98,.98,fill=False,edgecolor="#e76f51",lw=3))
    ax.set_xticks(range(len(p.columns)),[f"{x:.2f}" for x in p.columns])
    ax.set_yticks(range(len(p.index)),[f"{x:.2f}" for x in p.index])
    ax.set(xlabel="Obsolescence weight",ylabel="Cannibalisation weight",
           title="M2 validation profit · July–December 2024")
    fig.colorbar(im,ax=ax,shrink=.8,label="Profit (thousands of monetary units)")
    ax.text(.5,-.18,"Outlined cell: selected on validation data only.",transform=ax.transAxes,ha="center",fontsize=9)
    save(fig,"fig05_validation_heatmap")


def extraction(e):
    e=e.set_index(["scope","signal_type"])
    metrics=["precision","recall","f1"]
    vals=np.array([e.loc[(s,"micro"),metrics].astype(float).to_numpy()*100
                   for s in ["conditional_negative_risk","end_to_end_negative_risk"]])
    fig,ax=plt.subplots(figsize=(9,4.4),layout="constrained")
    x=np.arange(3)
    for i,(v,lab,c) in enumerate(zip(vals,["Conditional extraction","End-to-end RAG–LLM"],[COLORS[0],COLORS[1]])):
        b=ax.bar(x+(i-.5)*.33,v,width=.30,label=lab,color=c)
        ax.bar_label(b,labels=[f"{k:.2f}%" for k in v],padding=3,fontsize=9)
    ax.set(xticks=x,xticklabels=["Precision","Recall","F1-score"],ylabel="Score (%)",ylim=(0,118))
    ax.set_yticks([0,25,50,75,100])
    ax.grid(axis="y",color="#dfe5eb",lw=.7)
    ax.set_axisbelow(True)
    ax.set_title("Negative lifecycle signal extraction · micro-average",loc="left",pad=10)
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.11),ncol=2)
    ax.text(.5,-.22,"Conditional: 57 retrieved focal pairs; end-to-end: full corpus, 72 annotated negative signals.",
            transform=ax.transAxes,ha="center",fontsize=9)
    save(fig,"fig06_extraction_evaluation")


def main():
    m=pd.read_csv(V2/"model_comparison.csv").set_index("model").loc[MODELS]
    s=pd.read_csv(V2/"sku_level_comparison.csv")
    v=pd.read_csv(V2/"validation_calibration.csv")
    params=json.loads((V2/"selected_policy_parameters.json").read_text())
    e=pd.read_csv(EVAL/"extraction_metrics.csv")
    assert len(m)==3 and m.total_demand.nunique()==1
    assert len(s)==24 and not s.duplicated(["sku_id","model"]).any()
    assert len(v[v.stage.eq("external_weights")])==16
    FIGURES.mkdir(parents=True,exist_ok=True)
    framework()
    performance(m)
    tradeoff(m)
    sku_profit(s)
    calibration(v,params)
    extraction(e)
    print(f"Completed: six figures, each PNG (300 dpi) and PDF, in {FIGURES}")


if __name__ == "__main__":
    main()
