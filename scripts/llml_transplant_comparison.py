"""Paired comparisons for the fixed whole-block routing transplants."""
import json
from pathlib import Path

import numpy as np

from scripts.llml_donor_comparison import macro_f1


def main():
    folder = Path("results/block_transplant")
    reports = [json.loads((folder/f"{d}.json").read_text()) for d in ("smollm2","qwen")]
    for key in ("ids","fit_ids","gold"):
        assert reports[0][key] == reports[1][key]
    for control in ("intact","skip"):
        assert reports[0]["arms"][control] == reports[1]["arms"][control]
    gold = np.array(reports[0]["gold"])
    draws = np.random.default_rng(421).integers(len(gold),size=(2000,len(gold)))
    summary = {}
    for report in reports:
        arms = report["arms"]
        p = np.array(arms["transplant"]["predictions"])
        contrasts = {}
        for arm in ("intact","skip","adapter_only","bypass_without_refit"):
            q = np.array(arms[arm]["predictions"])
            delta = [macro_f1(gold[i],p[i])-macro_f1(gold[i],q[i]) for i in draws]
            contrasts[arm] = dict(delta_f1=macro_f1(gold,p)-macro_f1(gold,q),
                                  interval=np.quantile(delta,[.025,.975]).tolist(),
                                  fixed=int(sum((p==gold)&(q!=gold))),
                                  broken=int(sum((p!=gold)&(q==gold))))
        summary[report["donor"]] = contrasts
    (folder/"comparison.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
