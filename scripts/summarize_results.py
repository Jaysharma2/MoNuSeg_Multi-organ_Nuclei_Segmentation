"""Print a Markdown table (mean ± sample std) from one or more ``metrics.json`` files written by
``monuseg evaluate``, optionally excluding images.

    python scripts/summarize_results.py results/committed_checkpoint_98_44/*/metrics.json \
        --exclude TCGA-2Z-A9J9-01A-01-TS1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from monuseg.metrics import fmt_mean_std, summarize

KEYS = ["dice", "iou", "precision", "recall", "specificity", "accuracy", "baseline_accuracy", "aji", "pq"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("metrics", nargs="+")
    ap.add_argument("--exclude", action="append", default=[])
    a = ap.parse_args()
    print("| Run | Images | " + " | ".join(KEYS) + " |")
    print("|---|---|" + "---|" * len(KEYS))
    for path in a.metrics:
        res = json.loads(Path(path).read_text())
        for excl in ([], a.exclude) if a.exclude else ([],):
            rows = [r for r in res["per_image"] if r["image"] not in set(excl)]
            s = summarize(rows, KEYS)
            label = Path(path).parent.name + (f" (excluding {', '.join(excl)})" if excl else "")
            print(f"| {label} | {len(rows)} | " + " | ".join(fmt_mean_std(s[k], 3) for k in KEYS) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
