"""Check early label recurrence and dashboard sample size without scoring a replay."""

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from statistics import NormalDist

SOURCE = Path("artifacts/repo_memory/test.parquet")
SHA256 = "db4f70ef735b3162c74801ddcdf8d7bae8d704193788c6d844f898c20b571cbb"
REPOS = ("sympy/sympy", "scikit-learn/scikit-learn")


def package_labels(test_patch: str) -> tuple[str, ...]:
    """For evaluation or past feedback only. These are edited tests, not failures."""
    paths = re.findall(r"^diff --git a/\S+ b/(\S+)", test_patch, re.M)
    return tuple(sorted({
        path.split("/tests/", 1)[0] for path in paths
        if "/tests/" in path and path.rsplit("/", 1)[-1].startswith("test_")
        and path.endswith(".py")
    }))


def required_users(icc: float, *, decisions=20, gain=0.05, discordance=0.25) -> int:
    """Approximate 80% power for a paired difference with equal user clusters."""
    if not (0 <= icc <= 1 and decisions >= 1 and 0 < gain <= discordance <= 1):
        raise ValueError("Invalid cluster or paired outcome assumptions")
    normal = NormalDist()
    z = normal.inv_cdf(0.975) + normal.inv_cdf(0.80)
    variance = (discordance - gain**2) * (1 + (decisions - 1) * icc) / decisions
    return math.ceil(z**2 * variance / gain**2)


def main():
    import pyarrow.parquet as pq

    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected SWE-bench snapshot")
    for repo in REPOS:
        rows = pq.read_table(SOURCE, filters=[("repo", "=", repo)],
                             columns=["created_at", "instance_id", "test_patch"]).to_pylist()
        rows.sort(key=lambda row: (row["created_at"], row["instance_id"]))
        h, d = len(rows) * 3 // 5, len(rows) * 4 // 5
        labels = [package_labels(row["test_patch"]) for row in rows[:h]]
        counts = Counter(label for group in labels for label in group)
        print(repo, "raw splits", (h, d - h, len(rows) - d),
              "history labeled", sum(map(bool, labels)), "packages", len(counts),
              "recurring", sum(count >= 2 for count in counts.values()))
    for icc in (0.05, 0.10, 0.20):
        print("ICC", icc, "required independent users", required_users(icc))


if __name__ == "__main__":
    main()
