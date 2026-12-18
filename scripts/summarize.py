"""Aggregate per-run reports into the tables the README and the paper use (reports/summary.json).

For every variant: mean and standard deviation over seeds of test AUC (in-dataset Celeb-DF and each cross-dataset
test set), video-level AUC, F1, balanced accuracy and robustness AUCs, plus a paired grouped-bootstrap AUC difference
against the MobileNetV2 baseline for each seed (same test frames, so the comparison is exact).

    python scripts/summarize.py --reports reports --runs runs --out reports/summary.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ["mobilenetv2", "fft", "fft_fam", "mhsa", "lfat"]


def mean_sd(xs: list[float]) -> dict:
    a = np.array([x for x in xs if x is not None and not np.isnan(x)], float)
    return {"mean": round(float(a.mean()), 4), "sd": round(float(a.std(ddof=1)), 4) if len(a) > 1 else None,
            "n_seeds": len(a)} if len(a) else {"mean": None, "sd": None, "n_seeds": 0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("reports/summary.json"))
    ap.add_argument("--boot", type=int, default=1000)
    args = ap.parse_args()

    reps = [json.loads(p.read_text()) for p in sorted(args.reports.glob("*_s[0-9]*.json"))]
    by_variant: dict[str, list[dict]] = {}
    for r in reps:
        by_variant.setdefault(r["variant"], []).append(r)

    summary = {"variants": {}}
    for v in [v for v in ORDER if v in by_variant] + sorted(set(by_variant) - set(ORDER)):
        rs = by_variant[v]
        datasets = sorted(rs[0]["per_dataset"])
        row = {"seeds": [r["seed"] for r in rs], "val_auc": mean_sd([r["val_auc"] for r in rs])}
        for d in datasets:
            row[d] = {k: mean_sd([r["per_dataset"][d]["frames"][k] for r in rs])
                      for k in ("auc", "ap", "f1", "balanced_accuracy")}
            row[d]["video_auc"] = mean_sd([r["per_dataset"][d]["videos"]["auc"] for r in rs])
        if "robustness_auc" in rs[0]:
            row["robustness_auc"] = {k: mean_sd([r["robustness_auc"][k] for r in rs]) for k in rs[0]["robustness_auc"]}
        summary["variants"][v] = row

    # paired comparison with the baseline, per seed, on the in-dataset (celebdf) test frames
    if args.runs.exists() and "mobilenetv2" in by_variant:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from lfat.stats import paired_auc_diff

        for v in summary["variants"]:
            if v == "mobilenetv2":
                continue
            diffs = []
            for seed in summary["variants"][v]["seeds"]:
                a, b = args.runs / f"{v}_s{seed}" / "test_predictions.csv", \
                    args.runs / f"mobilenetv2_s{seed}" / "test_predictions.csv"
                if a.exists() and b.exists():
                    da = pd.read_csv(a, index_col="row").query("dataset == 'celebdf'")
                    db = pd.read_csv(b, index_col="row").query("dataset == 'celebdf'")
                    diffs.append({"seed": seed, **paired_auc_diff(da, db, args.boot, seed)})
            summary["variants"][v]["vs_mobilenetv2_celebdf"] = diffs

    eff = args.reports / "efficiency.json"
    if eff.exists():
        summary["efficiency"] = json.loads(eff.read_text())
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2)[:4000])


if __name__ == "__main__":
    main()
