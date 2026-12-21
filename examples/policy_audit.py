"""Identify the exact validation cases vetoing each edit, without changing the online run."""

import json
import torch

from examples.policy_data import CACHE, OUT
from weight_space.policy_memory import PolicyMemlet


def main():
    torch.set_num_threads(1)
    program = PolicyMemlet.load(OUT/"start.safetensors")
    final = PolicyMemlet.load(OUT/"end.safetensors")
    stream = json.loads((OUT/"episodes.json").read_text())
    predictions = json.loads((OUT/"predictions.json").read_text())
    features = torch.load(CACHE/"features.pt", weights_only=True, map_location="cpu")
    hidden = [program.hidden(features[i], r["context"]) for i, r in enumerate(stream)]
    # Recover the exact chronological anchor bank by replaying development from the initial fit.
    from examples.policy_data import ACTIONS, CONTEXTS
    initial = PolicyMemlet.compile(ACTIONS, CONTEXTS, features[:64],
        [r["context"] for r in stream[:64]], [r["label"] for r in stream[:64]], features[240:])
    anchors = []
    log = []
    current = initial
    for i, row in enumerate(stream):
        if i == 96:
            assert torch.equal(current.weights, program.weights)
        h = hidden[i]
        target = row["label"]
        prediction = int((h @ current.weights).argmax())
        if i >= 96:
            assert prediction == predictions[i-96]["scores"]["memlet"]
        if prediction == target:
            anchors = (anchors+[h])[-8:]
            continue
        if i < 64:
            continue
        proposal, status = current.correct(h, target, anchors)
        if i < 96:
            current = proposal
            continue
        veto = []
        if status == "accepted":
            assert int((h @ proposal.weights).argmax()) == target
            for j in range(80, 96):
                old = int((hidden[j] @ current.weights).argmax())
                new = int((hidden[j] @ proposal.weights).argmax())
                if old == stream[j]["label"] and new != old:
                    veto.append(j)
        if veto:
            status = "validation"
        else:
            current = proposal
        assert status == predictions[i-96]["status"]
        obsolete = [j for j in veto if stream[j]["topic"] == 2 and stream[j]["context"] == 1 and i >= 120]
        log.append(dict(index=i, shifted=row["shifted"], status=status, veto=veto, obsolete=obsolete,
                        retained=int((h @ final.weights).argmax()) == target))
    assert torch.equal(current.weights, final.weights)
    (OUT/"audit.json").write_text(json.dumps(log, indent=2)+"\n")
    for changed in (True,False):
        rows = [x for x in log if x["shifted"] == changed]
        print("changed", changed, "vetoed", sum(bool(x["veto"]) for x in rows),
              "obsolete only", sum(bool(x["veto"]) and x["obsolete"] == x["veto"] for x in rows),
              "retained of accepted", sum(x["retained"] and not x["veto"] for x in rows))


if __name__ == "__main__":
    main()
