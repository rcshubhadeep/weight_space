"""Rebuild README figures from archived predictions with the standard library."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads((ROOT / "results" / path).read_text(encoding="utf-8"))


def chart(name, title, rows):
    height = 90 + 44 * len(rows)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 {height}" role="img">',
        f'<title>{title}</title>',
        '<rect width="100%" height="100%" rx="12" fill="#f6f8fc"/>',
        '<g font-family="Arial, sans-serif" font-size="17" fill="#172c45">',
        f'<text x="24" y="38" font-size="21" font-weight="bold">{title}</text>',
    ]
    for i, (label, score, value, color) in enumerate(rows):
        y = 82 + i * 44
        parts.append(f'<text x="24" y="{y}">{label}</text>')
        for width, fill in [(460, "#e2e8f2"), (460 * score, color)]:
            parts.append(f'<rect x="248" y="{y-17}" width="{width:.2f}" height="21" rx="4" fill="{fill}"/>')
        parts.append(f'<text x="818" y="{y}" text-anchor="end" font-weight="bold">{value}</text>')
    path = ROOT / "docs" / "figures" / f"{name}.svg"
    path.write_text("\n".join(parts + ["</g></svg>", ""]), encoding="utf-8", newline="\n")


def main():
    teal, blue, gray = "#007e73", "#4766bc", "#71839d"
    sms = load("sms_controls/report.json")["test"]
    rows = []
    for key, label, color in [
        ("zero", "Zero-shot", gray),
        ("four_shot", "Four-shot", blue),
        ("lora", "LoRA", blue),
        ("edit", "Two output rows", teal),
    ]:
        score = sms[key]["macro_f1"]
        rows.append((label, score, f"{100*score:.2f}", color))
    chart("sms-comparison", "SMS spam detection   /   Macro F1 out of 100", rows)

    tickets = load("two_speed_memory/records.json")
    shifted = [r for r in tickets if r["regime"] == "shifted_policy"]
    rows = []
    for group, sample in [("Overall", tickets), ("Shifted", shifted)]:
        for key, label, color in [("two_speed", "two-speed", teal), ("rec_fast", "fast ridge", blue)]:
            hits = sum(r["preds"][key] == r["label"] for r in sample)
            rows.append((f"{group} · {label}", hits / len(sample), f"{hits} / {len(sample)}", color))
    chart("policy-shift", "Firefox routing   /   Share of decisions correct", rows)


if __name__ == "__main__":
    main()
