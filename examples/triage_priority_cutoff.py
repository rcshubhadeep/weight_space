"""Recalibrate the exported stage-one priority score using unused 2023 labels."""
import json
import numpy as np

from examples.triage_children import OUT, dataset, labels, encode
from examples.triage_stage2 import cutoff, priority, fresh_rows


def run():
    train,test=dataset()
    y,t=labels(train),labels(test)
    rng=np.random.default_rng(317)
    fit=np.concatenate([rng.permutation(np.where(y[:,c]==1)[0])[:16] for c in range(8)])
    dev=np.setdiff1d(np.arange(len(train)),fit)
    with np.load(OUT/"children.npz",allow_pickle=False) as child:
        def margins(rows):
            return (np.stack([encode(r["summary"],child["features"].tolist()) for r in rows])
                    @child["weights"])[:,8]
        threshold=float(cutoff(margins(train)[dev],y[dev,8]))
        p=margins(test)
        # Subtracting the threshold from the intercept preserves the existing inference API.
        w=child["weights"].copy()
        w[-1,8]-=threshold
        np.savez_compressed(OUT/"children_calibrated.npz",weights=w,features=child["features"],
                            components=child["components"])
        later=fresh_rows(train,test)
        later_scores=margins(later)
        later_y=labels(later)[:,8]
    report=dict(calibration_rows=len(dev),threshold=threshold,original=priority(p,t[:,8]),
                adjusted=priority(p,t[:,8],threshold),always_high=priority(np.ones(len(t)),t[:,8]))
    report["2026"]=dict(n=len(later),high=int((later_y>0).sum()),original=priority(later_scores,later_y),
                        adjusted=priority(later_scores,later_y,threshold),
                        always_high=priority(np.ones(len(later)),later_y))
    (OUT/"stage2_child_cutoff.json").write_text(json.dumps(report,indent=2))


if __name__=="__main__":
    run()
