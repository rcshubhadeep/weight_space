"""Render the offline experiment from the saved report."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("results/memlet_policy")


def main():
    report = json.loads((OUT/"summary.json").read_text())
    names = ["hashed", "ridge", "knn", "context_ridge", "centroid", "memlet"]
    titles = ["Hashed MLP", "Linear ridge", "4-NN", "Context ridge",
              "Centroids only", "Memlet v2"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
    fig.subplots_adjust(left=.16, right=.97, top=.72, bottom=.2, wspace=.20)
    fig.text(.035,.89,"The changed rule exposed a weakness hidden by overall accuracy",
             weight="bold", fontsize=16, color="#182a41")
    fig.text(.035,.805,"Correct queue predictions. The two panels on the right cover only the 120 cases after the policy change.",
             fontsize=10)
    for ax, key, label in zip(axes, ["all","stable","changed"], ["Entire replay","Unchanged rules","Changed rule"]):
        block = report["hits"][key]
        ax.set_title(f"{label}  ·  {block['n']} cases", loc="left", weight="bold", fontsize=11)
        for i, name in enumerate(names):
            pct = 100*block[name]/block["n"]
            color = {"context_ridge":"#116563","memlet":"#b24826"}.get(name, "#a7baca")
            ax.barh(-i, pct, height=.66, color=color)
            ax.text(pct+2, -i, str(block[name]), va="center", fontsize=10)
        ax.set_yticks(range(0,-len(names),-1), titles)
        ax.set_xlim(0,105)
        ax.set_xticks([0,50,100], ["0%","50%","100%"])
        ax.tick_params(length=0, pad=6, colors="#34435b")
        for side in ax.spines.values():
            side.set_visible(False)
    fig.text(.035,.04,"240 public Firefox titles with simulated routing decisions. The first 96 examples supplied history and development data.",fontsize=10)
    fig.savefig(OUT/"policy.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
