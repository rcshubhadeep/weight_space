"""Recompute results from frozen prediction files. Never contacts an API."""

import json
from collections import Counter
from pathlib import Path

OUT = Path("results/memlet_replay")
ARMS = ("catalog", "simple", "memlet")


def read(name):
    return json.loads((OUT / f"{name}.json").read_text())


def menu(row, arm, control):
    if arm == "catalog":
        return row["catalog"]
    name = control if arm == "simple" else "memlet"
    return list(dict.fromkeys(row["top"][name] + row["top"]["frequency"]))[:3]


def summarize(report, records):
    rows = report["replay"]
    control = report["control"]
    result = {}
    for arm in ARMS:
        counts = Counter(dict(hit=0, available=0, first=0, invalid=0, fixed=0, broke=0,
                              excluded_correct=0, input_tokens=0, seconds=0.0))
        for row in rows:
            choices = menu(row, arm, control)
            answer = records[row["id"], arm]
            assert answer["answer"] is None or answer["answer"] in choices
            found = not set(row["gold"]).isdisjoint(choices)
            baseline = records[row["id"], "catalog"]["answer"] in row["gold"]
            correct = answer["answer"] in row["gold"]
            counts["hit"] += correct
            counts["first"] += answer["answer"] == choices[0]
            counts["available"] += found
            counts["invalid"] += answer["answer"] is None
            counts["fixed"] += correct and not baseline
            counts["broke"] += baseline and not correct
            counts["excluded_correct"] += baseline and not found
            for name in ("input_tokens", "output_tokens", "cost", "seconds"):
                if name in answer:
                    counts[name] += answer[name]
        result[arm] = dict(counts)
    return result


def chart(result):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.1), sharey=True)
    fig.subplots_adjust(left=.18, right=.97, bottom=.22, top=.75, wspace=.17)
    colors = ["#126b66", "#e7a451", "#dce3ec"]
    labels = ["Correct", "Correct option offered but missed", "No correct option offered"]
    fig.text(.04, .91, "Where did package routing fail?", fontsize=19, weight="bold", color="#172c41")
    fig.text(.04, .846, "Share of issues by outcome. Labels show the number answered correctly.", fontsize=11)
    for ax, (slug, title) in zip(axes, [("sympy", "SymPy"), ("scikit-learn", "scikit-learn")]):
        report = result[slug]
        n = report["n"]
        ax.set_title(f"{title}  ·  {n} issues", loc="left", fontsize=12, weight="bold")
        ticks = []
        for model, short in [("qwen", "Qwen"), ("opus", "Opus")]:
            for arm, label in zip(ARMS, ["catalog", "rule", "Memlet"]):
                stats = report[model][arm]
                x, y = 0, 6 - len(ticks) - int(model == "opus")
                ticks.append((y, f"{short}  /  {label}"))
                for count, color in zip([stats["hit"], stats["available"]-stats["hit"], n-stats["available"]], colors):
                    ax.barh(y, 100*count/n, left=x, height=.76, color=color)
                    x += 100*count/n
                ax.text(2, y, str(stats["hit"]), color="white", va="center", weight="bold")
        ax.set_yticks(*zip(*ticks))
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlim(0, 100)
        ax.tick_params(length=0, pad=7, colors="#354c61")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(handles=[Patch(color=c, label=l) for c,l in zip(colors, labels)],
               loc="lower center", ncols=3, frameon=False, bbox_to_anchor=(.5,.025))
    fig.savefig(OUT / "routing.png", dpi=150)
    plt.close(fig)


def main():
    reports = {slug: read(slug) for slug in ("sympy", "scikit-learn")}
    expected = {(r["id"], arm) for report in reports.values() for r in report["replay"] for arm in ARMS}
    combined = {}
    for model in ("qwen", "opus"):
        entries = read(model)
        table = {(r["id"], r["arm"]): r for r in entries}
        if len(table) != len(entries) or set(table) != expected:
            raise ValueError(f"Incomplete {model} replay")
        combined[model] = table
    for key in expected:
        assert combined["qwen"][key]["digest"] == combined["opus"][key]["digest"]
        assert combined["opus"][key]["status"] == "ok"
    result = {}
    for slug, report in reports.items():
        rows = report["replay"]
        hits = {name: sum(r[name] in r["gold"] for r in rows) for name in report["hits"]}
        assert hits == report["hits"]
        assert report["control"] == max((x for x in hits if x != "memlet"), key=report["dev_hits"].get)
        assert all(r["catalog"] == sorted(set(r["catalog"])) for r in rows)
        for prev, row in zip(rows, rows[1:]):
            assert set(row["catalog"]) == set(prev["catalog"]) | set(prev["gold"])
        locality = read(slug + "_locality")
        pairs = locality["pairs"]
        assert len(pairs) == sum(min(10, len(rows)-i-1) for i,r in enumerate(rows) if r["memlet"] not in r["gold"])
        for related, values in locality["summary"].items():
            subset = [p for p in pairs if p["related"] == (related == "related")]
            assert len(subset) == values["total"]
            assert sum(p["updated"] in p["gold"] for p in subset) == values["correct"]
            assert sum(p["withheld"] in p["gold"] for p in subset) == values["reference"]
        result[slug] = dict(n=len(rows), direct=hits, control=report["control"],
                            locality=locality["summary"],
                            **{model:summarize(report, table) for model, table in combined.items()})
    result["api_usd"] = round(sum(r["cost"] for r in combined["opus"].values()), 8)
    print(json.dumps(result, indent=2))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
    chart(result)


if __name__ == "__main__":
    main()
