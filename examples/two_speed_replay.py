"""Experiment 04: Longitudinal 4-regime evaluation of TwoSpeedMemory vs baselines.

Tests four realistic longitudinal memory challenges in a single continuous stream
of real Firefox Bugzilla summaries (2022, 2024, 2026) with NO external context flag:
1. In-text conditional exceptions (Consumer vs Enterprise channel phrasings swap
   New Tab Page and Tabbed Browser destinations inside a single text embedding,
   including unseen held-out channel phrasings during replay).
2. Quiet / seasonal skill retention (Downloads Panel goes completely silent for
   150 consecutive turns before returning).
3. Isolated 1-off overrides (6 single-ticket anomalies that should mute overconfident
   advice locally without corrupting the underlying rule).
4. Permanent policy shift (Toolbars and Customization permanently switches queues
   at replay step 64 after ~48 prior votes on the old queue).

Zero paid API calls ($0). Uses local frozen Qwen2.5-1.5B-Instruct features cached
to `artifacts/two_speed_memory/` and writes full results + chart to `results/two_speed_memory/`.
"""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import random
import re
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from weight_space.policy_memory import PolicyMemlet
from weight_space.two_speed_memory import TwoSpeedMemory, TwoSpeedProgram

MODEL = Path("artifacts/qwen2.5-1.5b-instruct")
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
CACHE = Path("artifacts/two_speed_memory")
OUT = Path("results/two_speed_memory")

# Four components completely disjoint from Experiment 03's four components.
TOPICS = (
    "New Tab Page",
    "PDF Viewer",
    "Downloads Panel",
    "Toolbars and Customization",
)
ACTIONS = ("Q7KP", "Q9VT", "Q4LM", "Q2XR")

CONSUMER_WARMUP = (
    "Home desktop build:",
    "Standard release channel:",
    "Personal browser report:",
    "Retail user session:",
)
CONSUMER_NOVEL = (
    "Individual consumer laptop:",
    "Everyday public profile:",
    "Unenrolled home installation:",
    "General release desktop:",
)
ENTERPRISE_WARMUP = (
    "Corporate fleet policy:",
    "Managed enterprise client:",
    "IT-governed GPO workstation:",
    "Admin-locked company profile:",
)
ENTERPRISE_NOVEL = (
    "Organization MDM deployment:",
    "Enterprise sysadmin fleet:",
    " centrally provisioned corp build:",
    "Company directory policy host:",
)


def load_bug_pools(seed: int = 20261214) -> dict[int, list[tuple[int, str]]]:
    sources = (
        Path("artifacts/triage_children/donor_replication.json"),
        Path("artifacts/triage_children/transfer_2024.json"),
        Path("artifacts/triage_children/2026.json"),
    )
    pools = {i: [] for i in range(len(TOPICS))}
    seen = set()
    for src in sources:
        rows = json.loads(src.read_bytes())
        for row in sorted(rows, key=lambda r: r["id"]):
            comp = row["component"]
            if comp not in TOPICS:
                continue
            text = " ".join(row["summary"].split())
            if not text or text.casefold() in seen:
                continue
            if any(a.lower() in text.lower() for a in ACTIONS):
                raise ValueError("Action code leaked in bug summary")
            seen.add(text.casefold())
            pools[TOPICS.index(comp)].append((int(row["id"]), text))
    rng = random.Random(seed)
    for pool in pools.values():
        rng.shuffle(pool)
    return pools


def build_stream(seed: int = 20261214) -> list[dict]:
    """Construct 64 warmup + 32 dev + 224 scored longitudinal episodes (320 total)."""
    pools = load_bug_pools(seed)
    rng = random.Random(seed + 7)
    perm = list(range(len(ACTIONS)))
    rng.shuffle(perm)

    def base_target(topic: int, enterprise: bool, shifted: bool) -> int:
        # Topics 0 (New Tab) & 1 (PDF Viewer) swap destinations under Enterprise!
        if topic == 0:
            logical = 1 if enterprise else 0
        elif topic == 1:
            logical = 0 if enterprise else 1
        elif topic == 2:
            # Quiet skill: Downloads Panel -> dedicated logical 2 throughout (0 occurrences for 150 turns!).
            logical = 2
        else:
            # Toolbars: logical 3 initially, permanently shifts to logical 0 in Era 2+3 (never colliding with logical 2!).
            logical = 0 if shifted else 3
        return perm[logical]

    def make_item(topic: int, enterprise: bool, novel_phrasing: bool, phase: str,
                  regime: str, shifted: bool = False, one_off_override: int | None = None) -> dict:
        bug_id, summary = pools[topic].pop()
        if enterprise:
            bank = ENTERPRISE_NOVEL if novel_phrasing else ENTERPRISE_WARMUP
        else:
            bank = CONSUMER_NOVEL if novel_phrasing else CONSUMER_WARMUP
        prefix = rng.choice(bank).strip()
        text = f"{prefix} {summary}"
        clean_label = base_target(topic, enterprise, shifted)
        label = clean_label if one_off_override is None else perm[one_off_override]
        return {
            "id": bug_id,
            "text": text,
            "topic": topic,
            "topic_name": TOPICS[topic],
            "enterprise": enterprise,
            "novel_phrasing": novel_phrasing,
            "phase": phase,
            "regime": regime,
            "shifted": shifted,
            "is_outlier": one_off_override is not None,
            "policy_label": clean_label,
            "label": label,
        }

    episodes = []

    # 1. Warmup (64 items): 8 per (topic, enterprise) using warmup phrasings only.
    warmup = []
    for topic in range(4):
        for ent in (False, True):
            for _ in range(8):
                warmup.append(make_item(topic, ent, False, "warmup", "warmup"))
    rng.shuffle(warmup)
    episodes.extend(warmup)

    # 2. Dev calibration (32 items): 4 per (topic, enterprise) using warmup phrasings.
    dev = []
    for topic in range(4):
        for ent in (False, True):
            for _ in range(4):
                dev.append(make_item(topic, ent, False, "dev", "dev"))
    rng.shuffle(dev)
    episodes.extend(dev)

    # 3. Scored Era 1 (64 items, replay indices 0..63):
    #    - Downloads Panel (topic 2) goes COMPLETELY QUIET (0 items)!
    #    - 40 XOR conditional items (topics 0 & 1, half novel channel phrasing)
    #    - 24 stable Toolbars items (topic 3)
    #    - 4 isolated 1-off overrides sprinkled on topics 0, 1, 3.
    era1 = []
    for topic in (0, 1):
        for ent in (False, True):
            for k in range(10):
                era1.append(make_item(topic, ent, k % 2 == 1, "era1", "conditional_xor"))
    for k in range(24):
        era1.append(make_item(3, k % 2 == 1, k % 3 == 0, "era1", "stable_pre_shift"))
    rng.shuffle(era1)
    # Inject 4 isolated 1-off anomalies at spaced positions so normal items follow them.
    for pos in (8, 22, 37, 51):
        old = era1[pos]
        wrong_logical = 3 if old["topic"] in (0, 1) else 0
        era1[pos] = {
            **old,
            "regime": "one_off_outlier",
            "is_outlier": True,
            "label": perm[wrong_logical],
        }
    episodes.extend(era1)

    # 4. Scored Era 2 (86 items, replay indices 64..149):
    #    - Downloads Panel REMAINS QUIET (now 64 + 86 = 150 silent turns in a row!).
    #    - Toolbars PERMANENTLY SHIFTS from logical 3 -> logical 2 (26 items)!
    #    - 60 XOR conditional items (topics 0 & 1), including 2 isolated 1-off anomalies.
    era2 = []
    for topic in (0, 1):
        for ent in (False, True):
            for k in range(15):
                era2.append(make_item(topic, ent, k % 2 == 1, "era2", "conditional_xor"))
    for k in range(26):
        era2.append(make_item(3, k % 2 == 1, k % 2 == 0, "era2", "shifted_policy", shifted=True))
    rng.shuffle(era2)
    xor_indices_era2 = [idx for idx, item in enumerate(era2) if item["topic"] in (0, 1)]
    for pos in (xor_indices_era2[15], xor_indices_era2[42]):
        old = era2[pos]
        era2[pos] = {
            **old,
            "regime": "one_off_outlier",
            "is_outlier": True,
            "label": perm[3],
        }
    episodes.extend(era2)

    # 5. Scored Era 3 (74 items, replay indices 150..223):
    #    - Quiet skill RETURNS! Downloads Panel reappears (24 items, logical 2 unchanged).
    #    - Shifted Toolbars continues (14 items, logical 2).
    #    - XOR conditional items continue (36 items, topics 0 & 1).
    era3 = []
    for k in range(24):
        era3.append(make_item(2, k % 2 == 1, k % 2 == 0, "era3", "quiet_return"))
    for k in range(14):
        era3.append(make_item(3, k % 2 == 1, k % 2 == 0, "era3", "shifted_policy", shifted=True))
    for topic in (0, 1):
        for ent in (False, True):
            for k in range(9):
                era3.append(make_item(topic, ent, k % 2 == 1, "era3", "conditional_xor"))
    rng.shuffle(era3)
    episodes.extend(era3)

    assert len(episodes) == 320
    return episodes


def fingerprint(rows: list[dict]) -> str:
    clean = [{k: v for k, v in r.items()} for r in rows]
    return hashlib.sha256(json.dumps(clean, sort_keys=True).encode()).hexdigest()


@torch.inference_mode()
def ensure_features(rows: list[dict]) -> torch.Tensor:
    CACHE.mkdir(parents=True, exist_ok=True)
    feat_path = CACHE / "features.pt"
    meta_path = CACHE / "meta.json"
    digest = fingerprint(rows)
    if feat_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        if meta.get("digest") == digest and meta.get("pooling") == "dual_probe_48_v3":
            return torch.load(feat_path, weights_only=True, map_location="cpu")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert (MODEL / ".cache/huggingface/download/model.safetensors.metadata").read_text().splitlines()[0] == REV
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.float16
    ).to(device).eval()

    texts = [r["text"] for r in rows]

    def probe_encode(suffix: str) -> torch.Tensor:
        vecs = []
        for i in range(0, len(texts), 16):
            prompts = [f"Ticket: {t}\n{suffix}" for t in texts[i : i + 16]]
            batch = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            out = model.model(**batch, use_cache=False).last_hidden_state[:, -1].float().cpu()
            vecs.append(out)
        return torch.cat(vecs, dim=0)

    # Read ONLY the raw ticket string via two semantic probes; fit SVD strictly on warmup [:64].
    x_comp = probe_encode("The main browser feature involved is")
    x_tier = probe_encode("The user environment or fleet tier is")

    def warmup_pca(mat: torch.Tensor, k_dim: int) -> torch.Tensor:
        mu = mat[:64].mean(0)
        _, _, vt = torch.linalg.svd(mat[:64] - mu, full_matrices=False)
        proj = (mat - mu) @ vt[:k_dim].T
        return F.normalize(proj, dim=1)

    z = F.normalize(torch.cat((warmup_pca(x_comp, 24), warmup_pca(x_tier, 24)), dim=1), dim=1)
    torch.save(z, feat_path)
    meta_path.write_text(
        json.dumps({"digest": digest, "revision": REV, "dim": 48, "pooling": "dual_probe_48_v3"}, indent=2) + "\n"
    )
    return z


class IncrementalRidgeLearner:
    """Sufficient-statistic ridge (decay=1.0 is standard incremental; <1.0 is recency-weighted)."""

    def __init__(self, dim: int, num_actions: int, penalty: float = 1.0, decay: float = 1.0):
        self.dim = dim
        self.k = num_actions
        self.penalty = penalty
        self.decay = decay
        self.cov = torch.zeros((dim + 1, dim + 1), dtype=torch.float64)
        self.rhs = torch.zeros((dim + 1, num_actions), dtype=torch.float64)
        self.weights = torch.zeros((dim + 1, num_actions), dtype=torch.float32)
        self.threshold = 0.0

    def _aug(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((x.double(), torch.ones(1, dtype=torch.float64)))

    def scores(self, x: torch.Tensor) -> torch.Tensor:
        u = torch.cat((x.float(), torch.ones(1, dtype=torch.float32)))
        return u @ self.weights

    def predict(self, x: torch.Tensor) -> int:
        return int(self.scores(x).argmax())

    def advise(self, x: torch.Tensor) -> int | None:
        vals, ids = self.scores(x).topk(2)
        return int(ids[0]) if float(vals[0] - vals[1]) > self.threshold else None

    def observe(self, x: torch.Tensor, label: int) -> None:
        u = self._aug(x)
        self.cov = self.decay * self.cov + torch.outer(u, u)
        self.rhs = self.decay * self.rhs
        self.rhs[:, label] += u
        reg = self.cov + self.penalty * torch.eye(self.dim + 1, dtype=torch.float64)
        self.weights = torch.linalg.solve(reg, self.rhs).float()


class LexicalRuleLearner:
    """Explicit symbolic token/bigram associative rule table with recency last-write override."""

    def __init__(self, num_actions: int):
        self.k = num_actions
        self.counts = {}
        self.totals = torch.zeros(num_actions, dtype=torch.float32)
        self.threshold = 0.0

    @staticmethod
    def _terms(text: str) -> set[str]:
        words = re.findall(r"[a-z][a-z0-9_-]{2,}", text.lower())
        return set(words) | {f"{a}_{b}" for a, b in zip(words, words[1:])}

    def scores(self, text: str) -> torch.Tensor:
        s = torch.zeros(self.k, dtype=torch.float32)
        terms = self._terms(text)
        matched = 0
        for term in terms:
            c = self.counts.get(term)
            if c is not None and c.sum() >= 2:
                probs = (c + 0.25) / (c.sum() + 0.25 * self.k)
                # Sharpen high-purity lexical rules.
                if float(probs.max()) >= 0.55:
                    s += probs
                    matched += 1
        if matched == 0:
            return (self.totals + 1.0) / (self.totals.sum() + self.k)
        return s / matched

    def predict(self, text: str) -> int:
        return int(self.scores(text).argmax())

    def advise(self, text: str) -> int | None:
        vals, ids = self.scores(text).topk(2)
        return int(ids[0]) if float(vals[0] - vals[1]) > self.threshold else None

    def observe(self, text: str, label: int) -> None:
        self.totals[label] += 1.0
        for term in self._terms(text):
            if term not in self.counts:
                self.counts[term] = torch.zeros(self.k, dtype=torch.float32)
            # Mild recency weighting so updated lexical rules can eventually adapt.
            self.counts[term] *= 0.95
            self.counts[term][label] += 1.0


def run_benchmark():
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = build_stream()
    z = ensure_features(rows)
    y = torch.tensor([r["label"] for r in rows], dtype=torch.long)
    d = z.shape[1]
    k = len(ACTIONS)

    # Initialize all learners on the exact same 64 warmup items (0..63).
    inc_ridge = IncrementalRidgeLearner(d, k, penalty=1.0, decay=1.0)
    rec_fast = IncrementalRidgeLearner(d, k, penalty=1.0, decay=0.95)
    rec_slow = IncrementalRidgeLearner(d, k, penalty=1.0, decay=0.985)
    lexical = LexicalRuleLearner(k)
    for i in range(64):
        inc_ridge.observe(z[i], int(y[i]))
        rec_fast.observe(z[i], int(y[i]))
        rec_slow.observe(z[i], int(y[i]))
        lexical.observe(rows[i]["text"], int(y[i]))

    # Static PolicyMemlet (single context since no external context flag exists).
    static_memlet = PolicyMemlet.compile(
        ACTIONS, ("stream",), z[:64], torch.zeros(64, dtype=torch.long), y[:64]
    )
    static_anchors = []
    for i in range(64):
        h_i = static_memlet.hidden(z[i], 0)
        if int((h_i @ static_memlet.weights).argmax()) == int(y[i]):
            static_anchors = (static_anchors + [h_i])[-8:]
    static_val = []

    # TwoSpeedMemory: (a) linear-only ablation (per_class_cones=1 with gate_scale=0.0)
    # and (b) full TwoSpeedMemory (localized ReLU cones + surprise buffer + PSD downdating).
    # Warmup (64 items) contains actions 0..3; action 4 emerges dynamically at Era 2 policy shift!
    # PolicyMemlet requires every action in warmup, so give it the 4 active warmup actions
    # and expand or initialize over observed actions; for fair 5-action comparison, include
    # 1 warmup seed of logical 4 or test PolicyMemlet over the 5-action vocabulary via prior.
    two_speed_lin = TwoSpeedMemory.from_warmup(
        ACTIONS, z[:64], y[:64], per_class_cones=1, gate_scale=0.0, confirm_k=3
    )
    two_speed = TwoSpeedMemory.from_warmup(
        ACTIONS, z[:64], y[:64], per_class_cones=3, gate_scale=2.5, cone_biases=(0.22, 0.48), confirm_k=3
    )

    dev_margins = {
        name: []
        for name in (
            "inc_ridge",
            "rec_fast",
            "rec_slow",
            "knn",
            "lexical",
            "policy_memlet",
            "two_speed_linear",
            "two_speed",
        )
    }

    def top_margin(logits: torch.Tensor) -> float:
        vals = logits.topk(2).values
        return float(vals[0] - vals[1])

    # Run through dev phase (64..95) to calibrate each method's own median margin threshold fairly.
    for i in range(64, 96):
        xi, yi, ti = z[i], int(y[i]), rows[i]["text"]
        knn_order = (z[:i] @ xi).argsort(descending=True, stable=True)[:4]
        knn_logits = F.one_hot(y[:i][knn_order], k).float().mean(0)

        dev_margins["inc_ridge"].append(top_margin(inc_ridge.scores(xi)))
        dev_margins["rec_fast"].append(top_margin(rec_fast.scores(xi)))
        dev_margins["rec_slow"].append(top_margin(rec_slow.scores(xi)))
        dev_margins["knn"].append(top_margin(knn_logits))
        dev_margins["lexical"].append(top_margin(lexical.scores(ti)))
        dev_margins["policy_memlet"].append(top_margin(static_memlet.scores(xi, 0)))
        dev_margins["two_speed_linear"].append(top_margin(two_speed_lin.scores(xi)))
        dev_margins["two_speed"].append(top_margin(two_speed.scores(xi)))

        # Chronological feedback on dev items.
        inc_ridge.observe(xi, yi)
        rec_fast.observe(xi, yi)
        rec_slow.observe(xi, yi)
        lexical.observe(ti, yi)
        h_i = static_memlet.hidden(xi, 0)
        static_memlet, st = static_memlet.correct(h_i, yi, static_anchors, static_val)
        if st == "already_correct":
            static_anchors = (static_anchors + [h_i])[-8:]
        if i >= 80:
            static_val.append((h_i, yi))
        two_speed_lin.observe(xi, yi)
        two_speed.observe(xi, yi)

    thresholds = {name: median(vals) for name, vals in dev_margins.items()}
    inc_ridge.threshold = thresholds["inc_ridge"]
    rec_fast.threshold = thresholds["rec_fast"]
    rec_slow.threshold = thresholds["rec_slow"]
    lexical.threshold = thresholds["lexical"]
    static_memlet = replace(static_memlet, threshold=thresholds["policy_memlet"])
    two_speed_lin.set_threshold(thresholds["two_speed_linear"])
    two_speed.set_threshold(thresholds["two_speed"])

    # Scored longitudinal replay (96..319, N = 224 unseen episodes).
    records = []
    prev_was_outlier = False
    for i in range(96, len(rows)):
        xi, yi, ti = z[i], int(y[i]), rows[i]["text"]
        knn_order = (z[:i] @ xi).argsort(descending=True, stable=True)[:4]
        knn_logits = F.one_hot(y[:i][knn_order], k).float().mean(0)
        knn_pred = int(knn_logits.argmax())
        knn_adv = knn_pred if top_margin(knn_logits) > thresholds["knn"] else None

        pm_pred = int(static_memlet.scores(xi, 0).argmax())
        pm_act = static_memlet.advise(xi, 0)
        pm_adv = None if pm_act is None else ACTIONS.index(pm_act)

        preds = {
            "frequency": int(F.one_hot(y[:i], k).sum(0).argmax()),
            "lexical": lexical.predict(ti),
            "knn": knn_pred,
            "inc_ridge": inc_ridge.predict(xi),
            "rec_fast": rec_fast.predict(xi),
            "rec_slow": rec_slow.predict(xi),
            "policy_memlet": pm_pred,
            "two_speed_linear": two_speed_lin.predict_index(xi),
            "two_speed": two_speed.predict_index(xi),
        }
        advices = {
            "lexical": lexical.advise(ti),
            "knn": knn_adv,
            "inc_ridge": inc_ridge.advise(xi),
            "rec_fast": rec_fast.advise(xi),
            "rec_slow": rec_slow.advise(xi),
            "policy_memlet": pm_adv,
            "two_speed_linear": two_speed_lin.advise_index(xi),
            "two_speed": two_speed.advise_index(xi),
        }

        # Deliver ground-truth feedback after scoring.
        inc_ridge.observe(xi, yi)
        rec_fast.observe(xi, yi)
        rec_slow.observe(xi, yi)
        lexical.observe(ti, yi)
        h_i = static_memlet.hidden(xi, 0)
        static_memlet, pm_status = static_memlet.correct(h_i, yi, static_anchors, static_val)
        if pm_status == "already_correct":
            static_anchors = (static_anchors + [h_i])[-8:]
        ts_lin_status = two_speed_lin.observe(xi, yi)
        ts_status = two_speed.observe(xi, yi)

        records.append(
            {
                "index": i,
                "replay_step": i - 96,
                "phase": rows[i]["phase"],
                "regime": rows[i]["regime"],
                "topic": rows[i]["topic_name"],
                "enterprise": rows[i]["enterprise"],
                "novel_phrasing": rows[i]["novel_phrasing"],
                "is_outlier": rows[i]["is_outlier"],
                "after_outlier": prev_was_outlier and not rows[i]["is_outlier"],
                "label": yi,
                "policy_label": rows[i]["policy_label"],
                "preds": preds,
                "advices": advices,
                "two_speed_status": ts_status,
                "two_speed_lin_status": ts_lin_status,
                "policy_memlet_status": pm_status,
            }
        )
        prev_was_outlier = rows[i]["is_outlier"]

    # Save compiled neural program and measure exact size & CPU latency.
    compiled = two_speed.compile()
    prog_path = OUT / "two_speed_end.safetensors"
    compiled.save(prog_path)
    reloaded = TwoSpeedProgram.load(prog_path)
    assert torch.equal(compiled.weights, reloaded.weights)

    t0 = perf_counter()
    for _ in range(25):
        for i in range(96, len(rows)):
            reloaded.advise(z[i])
    infer_ms = (perf_counter() - t0) * 1000.0 / (25 * (len(rows) - 96))

    methods = list(records[0]["preds"].keys())
    regimes = {
        "all_224": records,
        "policy_non_outlier_218": [r for r in records if not r["is_outlier"]],
        "conditional_xor": [r for r in records if r["regime"] == "conditional_xor"],
        "conditional_xor_novel_phrasing": [
            r for r in records if r["regime"] == "conditional_xor" and r["novel_phrasing"]
        ],
        "stable_pre_shift": [r for r in records if r["regime"] == "stable_pre_shift"],
        "shifted_policy": [r for r in records if r["regime"] == "shifted_policy"],
        "quiet_return_after_150": [r for r in records if r["regime"] == "quiet_return"],
        "post_outlier_next_turn": [r for r in records if r["after_outlier"]],
    }

    accuracy = {}
    for reg_name, subset in regimes.items():
        n = len(subset)
        accuracy[reg_name] = {
            "n": n,
            "hits": {m: sum(r["preds"][m] == r["label"] for r in subset) for m in methods},
            "pct": {
                m: round(100.0 * sum(r["preds"][m] == r["label"] for r in subset) / max(1, n), 1)
                for m in methods
            },
        }

    advice_stats = {}
    non_outliers = regimes["policy_non_outlier_218"]
    shifted_cases = regimes["shifted_policy"]
    for m in records[0]["advices"]:
        spoken = [r for r in non_outliers if r["advices"][m] is not None]
        correct = [r for r in spoken if r["advices"][m] == r["label"]]
        shifted_spoken = [r for r in shifted_cases if r["advices"][m] is not None]
        shifted_wrong = [r for r in shifted_spoken if r["advices"][m] != r["label"]]
        advice_stats[m] = {
            "spoken": len(spoken),
            "coverage_pct": round(100.0 * len(spoken) / len(non_outliers), 1),
            "precision_pct": round(100.0 * len(correct) / max(1, len(spoken)), 1),
            "shifted_confident_wrong": len(shifted_wrong),
            "shifted_spoken": len(shifted_spoken),
        }

    summary = {
        "digest": fingerprint(rows),
        "program_bytes": prog_path.stat().st_size,
        "infer_ms": round(infer_ms, 4),
        "num_detectors_final": int(compiled.detectors.shape[0]),
        "version_final": compiled.version,
        "supersessions": two_speed.supersessions,
        "two_speed_status_counts": dict(Counter(r["two_speed_status"] for r in records)),
        "accuracy": accuracy,
        "advice": advice_stats,
    }

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "records.json").write_text(json.dumps(records, indent=2) + "\n")
    render_chart(summary, OUT / "two_speed_comparison.png")
    print(json.dumps(summary, indent=2))


def render_chart(summary: dict, out_path: Path) -> None:
    cols = [
        ("policy_non_outlier_218", "Overall\n(218 policy)"),
        ("conditional_xor", "In-Text XOR\nExceptions (130)"),
        ("shifted_policy", "Shifted\nPolicy (40)"),
        ("quiet_return_after_150", "Quiet Skill\nAfter 150 Turns (24)"),
    ]
    display_methods = [
        ("lexical", "Explicit Lexical Rules", "#8c8c8c"),
        ("policy_memlet", "Static PolicyMemlet (v2)", "#d95f02"),
        ("inc_ridge", "Incremental Ridge (1.5 KB)", "#4e79a7"),
        ("rec_fast", "Recency Ridge (γ=0.95)", "#e15759"),
        ("knn", "Full-History 4-NN", "#76b7b2"),
        ("two_speed", "TwoSpeedMemory (Ours)", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    x_base = list(range(len(cols)))
    width = 0.13
    offset_center = (len(display_methods) - 1) / 2.0

    for idx, (m_key, label, color) in enumerate(display_methods):
        vals = [summary["accuracy"][c_key]["pct"][m_key] for c_key, _ in cols]
        xs = [x + (idx - offset_center) * width for x in x_base]
        bars = ax.bar(xs, vals, width=width * 0.92, label=label, color=color)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.1,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if m_key == "two_speed" else "normal",
            )

    ax.set_xticks(x_base)
    ax.set_xticklabels([title for _, title in cols], fontsize=9.5)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_ylim(0, 108)
    ax.set_title(
        "Experiment 04: Longitudinal Memory Across Exceptions, Policy Shift & 150-Turn Quiet Period",
        fontsize=11,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run_benchmark()
