"""Prepare balanced small-data splits from AG News or UCI SMS in JSONL format."""

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq


def fetch(source, root):
    root.mkdir(parents=True, exist_ok=True)
    if source == "ag_news":
        from huggingface_hub import snapshot_download

        snapshot_download(
            "fancyzhx/ag_news",
            repo_type="dataset",
            revision="eb185aade064a813bc0b7f42de02595523103ca4",
            allow_patterns="data/*.parquet",
            local_dir=root / "ag_news",
        )
    else:
        path = root / "sms.zip"
        if not path.exists():
            with (
                urlopen(
                    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
                    timeout=60,
                ) as response,
                path.with_suffix(".partial").open("wb") as output,
            ):
                shutil.copyfileobj(response, output)
            path.with_suffix(".partial").replace(path)
        if (
            hashlib.sha256(path.read_bytes()).hexdigest()
            != "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaF9963ce3".lower()
        ):
            raise ValueError("SMS archive differs from the recorded source")


def read_pool(source, split, root, labels):
    if source == "sms":
        with zipfile.ZipFile(root / "sms.zip") as archive:
            for line in archive.read("SMSSpamCollection").decode("utf-8").splitlines():
                label, text = line.split("\t", 1)
                yield {"text": text, "label": label}
    else:
        path = next((root / "ag_news/data").glob(split + "-*.parquet"))
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield {"text": row["text"], "label": labels[row["label"]]}


def prepare(source, root):
    labels = json.loads(
        (Path(__file__).parent / "strategies" / f"{source}.json").read_text()
    )["labels"]
    rng = np.random.default_rng(608)
    seen = set()

    def pool(split):
        groups = {label: [] for label in labels}
        for row in read_pool(source, split, root, labels):
            key = " ".join(row["text"].casefold().split())
            if key and key not in seen:
                seen.add(key)
                groups[row["label"]].append(row)
        for group in groups.values():
            rng.shuffle(group)
        return groups

    groups = pool("train")
    dest = root / "splits" / source
    dest.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", 64), ("dev", 32), ("test", 256)):
        if source == "ag_news" and split == "test":
            groups = pool("test")
        rows = [
            group.pop()
            for group in groups.values()
            for _ in range(count // len(labels))
        ]
        rng.shuffle(rows)
        (dest / f"{split}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=("ag_news", "sms"))
    p.add_argument("--root", type=Path, default=Path("artifacts/library_demo"))
    p.add_argument(
        "--fetch",
        action="store_true",
        help="Download the pinned source before preparing splits",
    )
    args = p.parse_args()
    if args.fetch:
        fetch(args.source, args.root)
    prepare(args.source, args.root)
