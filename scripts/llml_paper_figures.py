"""Render manuscript figures directly from the frozen experiment reports."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "docs/figures"


def load(relative):
    return json.loads((ROOT / "results" / relative).read_text())


def frame(ax, ylabel):
    ax.spines[["top","right"]].set_visible(False)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis="y",color="#dfe5e8",linewidth=.8)


def main():
    DEST.mkdir(exist_ok=True)
    teal, blue, gray = "#006d68", "#355b93", "#626b74"
    data=load("triage_children/report.json")
    fig,ax=plt.subplots(figsize=(7.2,4.4),layout="constrained")
    budgets=[16,32,64,128]
    for arm,label,color,marker in [("combined","Written weights + fit",teal,"o"),
                                   ("fitted","Fit from zero",blue,"s"),("bag","Word/phrase baseline",gray,"^")]:
        runs=np.array([[r[arm]["route_macro_f1"] for r in data["budgets"][str(b)]] for b in budgets])
        ax.plot(budgets,runs.mean(1),label=label,marker=marker,color=color,linewidth=2)
    ax.axhline(data["authored"]["route_macro_f1"],linestyle="--",color="#923c23",label="Written weights alone")
    ax.set_xscale("log",base=2)
    ax.set_xticks(budgets,labels=budgets)
    ax.set_ylim(0,.85)
    ax.set_xlabel("Labeled training reports")
    frame(ax,"Routing macro F1")
    ax.legend(loc="lower right",frameon=False)
    ax.set_title("Written weights help most when labels are scarce",loc="left")
    fig.savefig(DEST/"llml-child-routing.png",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,3.8),layout="constrained")
    for i,name in enumerate(["qwen","liquid","smollm2"]):
        arms=load(f"bridge_replication/{name}.json")["arms"]
        gap=arms["skip"]["nll"]-arms["intact"]["nll"]
        for j,(arm,label,color) in enumerate([("offset","Mean offset",gray),("fitted","Rank-32 bridge",teal)]):
            value=100*(arms["skip"]["nll"]-arms[arm]["nll"])/gap
            bars=ax.bar(i+(j-.5)*.34,value,width=.32,color=color,label=label if i==0 else None)
            ax.bar_label(bars,labels=[f"{value:.1f}%"],padding=3)
    ax.set_xticks([0,1,2],["Qwen2.5-1.5B","LFM3-1.7B","SmolLM2-1.7B"])
    low,high=ax.get_ylim()
    ax.set_ylim(low-4 if low<0 else 0,max(80,high+5))
    frame(ax,"Loss increase recovered (%)")
    ax.legend(frameon=False)
    ax.set_title("How much damage can a fitted bridge repair?",loc="left")
    fig.savefig(DEST/"llml-bridge-recovery.png",dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.2,4.1),layout="constrained")
    methods=["Donor alone","Score blend","Donor states → Liquid"]
    x=np.arange(len(methods))
    for i,(name,label,color) in enumerate([("qwen","Qwen",blue),("smollm2","SmolLM2",teal)]):
        arms=load(f"triage_children/transfer_replication_{name}.json")["arms"]
        values=[arms[k]["macro_f1"] for k in (name,"blend","bridge")]
        bars=ax.bar(x+(i-.5)*.33,values,width=.31,color=color,label=label)
        ax.bar_label(bars,fmt="%.3f",padding=3)
    ax.axhline(arms["liquid"]["macro_f1"],color=gray,linestyle="--",label="Liquid alone")
    ax.set_xticks(x,methods)
    ax.set_ylim(0,.8)
    frame(ax,"Routing macro F1")
    ax.legend(ncols=3,frameon=False,loc="upper center")
    ax.set_title("A weak prompted router can still supply useful features",loc="left")
    fig.savefig(DEST/"llml-donor-routing.png",dpi=180)
    plt.close(fig)
    native=load("block_transplant/alignment.json")["arms"]
    values=[native[k]["macro_f1"] for k in ("identity","entry_only","exit_only","both")]
    values.extend(load(f"block_transplant/{d}.json")["arms"]["transplant"]["macro_f1"]
                  for d in ("qwen","smollm2"))
    fig,ax=plt.subplots(figsize=(7.3,3.8),layout="constrained")
    bars=ax.barh(["Liquid intact","Liquid · entry only","Liquid · exit only","Liquid · both",
                  "Qwen · both","SmolLM2 · both"],values,color=[gray,teal,teal,teal,blue,blue])
    ax.invert_yaxis()
    ax.set_xlim(0,.46)
    ax.bar_label(bars,fmt="%.3f",padding=4)
    ax.spines[["top","right"]].set_visible(False)
    ax.set_xlabel("Routing macro F1 on the same 315 reports")
    ax.set_title("The loss appears even with Liquid’s own block",loc="left")
    fig.savefig(DEST/"llml-native-block-control.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
