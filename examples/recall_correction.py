"""Offline Curvo-style source selection. All names, prompts and keys are fixtures."""
import json
from pathlib import Path
from weight_space.recall import RecallCorrection

SCOPE = ("workspace-a", "rep-a", "deal-17")
CRM = "hubspot@v1"
CALL = "meeting@v1"
CASES = [
    ("What amount should I forecast for this deal?", CRM),
    ("Give me the current forecast amount.", CRM),
    ("What is the approved deal value?", CRM),
    ("How much revenue should I book?", CRM),
    ("What price did the customer ask for?", CALL),
    ("What price did we discuss on the call?", CALL),
    ("What did the customer say about pricing?", CALL),
    ("What discount was requested in the meeting?", CALL),
    ("What is the closing date?", None),
    ("Who owns the customer relationship?", None),
    ("Schedule the next call.", None),
    ("Did they approve the security review?", None),
]


def main():
    out = Path("results/recall_correction")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "correction.safetensors"
    correction = RecallCorrection.learn(
        SCOPE, CRM, CALL,
        "Use the approved forecast amount for the deal",
        "What price did the customer request on the call?",
    )
    correction.save(path)
    saved = RecallCorrection.load(path)
    rows = []
    for message, target in CASES:
        prediction = saved.choose(SCOPE, message, {CRM, CALL})
        rows.append(dict(message=message, expected=target, selected=prediction))
    for scope, keys in [
        (("workspace-b", *SCOPE[1:]), {CRM, CALL}),
        ((SCOPE[0], "rep-b", SCOPE[2]), {CRM, CALL}),
        ((*SCOPE[:2], "deal-18"), {CRM, CALL}),
        (SCOPE, {CALL}), (SCOPE, {CALL, "hubspot@v2"}),
    ]:
        assert saved.choose(scope, "Use the approved forecast amount for the deal", keys) is None
    (out / "cases.json").write_text(json.dumps(rows, indent=2)+"\n")
    print(rows)


if __name__ == "__main__":
    main()
