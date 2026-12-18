"""Score a trained model on the TEST split, once. The decision threshold comes from the validation predictions saved by
lfat.train, so nothing about the test set feeds back into the model or the threshold.

    python -m lfat.evaluate --index data/index.csv --run runs/lfat_s0 [--robustness]

Reports (written to reports/<run name>.json and <run>/test_predictions.csv):
  * frame-level AUC, AP, accuracy, balanced accuracy, precision, recall, F1, each with a 95 % CI from a bootstrap over
    videos (frames of one video are not independent);
  * video-level AUC (mean frame probability per video);
  * every metric per test dataset, so a model trained on one dataset and tested on another (cross-dataset) is
    reported separately from in-dataset results;
  * --robustness: AUC under JPEG re-compression, Gaussian blur and down-scaling, the distortions social-media
    re-uploads apply.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from lfat.data import FrameDataset, transforms
from lfat.model import LFAT, LFATConfig
from lfat.stats import grouped_bootstrap, point_metrics, threshold_at_val, video_level
from lfat.train import predict

PERTURBATIONS = {
    "jpeg90": ("jpeg", 90), "jpeg70": ("jpeg", 70), "jpeg50": ("jpeg", 50), "jpeg30": ("jpeg", 30),
    "blur1": ("blur", 1.0), "blur2": ("blur", 2.0),
    "down0.5": ("down", 0.5), "down0.25": ("down", 0.25),
}


def perturbed_transform(kind: str, level, size: int = 224):
    from PIL import Image, ImageFilter

    base = transforms(False, size)

    def f(img):
        if kind == "jpeg":
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=int(level))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        elif kind == "blur":
            img = img.filter(ImageFilter.GaussianBlur(level))
        elif kind == "down":
            w, h = img.size
            img = img.resize((max(8, int(w * level)), max(8, int(h * level))), Image.BILINEAR).resize((w, h),
                                                                                                    Image.BILINEAR)
        return base(img)
    return f


def load_model(run: Path, device: str) -> tuple[LFAT, dict]:
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    model = LFAT(LFATConfig(**ck["config"]))
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), ck


def summarize(df: pd.DataFrame, thr: float, iters: int, seed: int) -> dict:
    vid = video_level(df)
    out = {"frames": point_metrics(df.label.values, df.prob.values, thr),
           "frames_ci95": grouped_bootstrap(df, thr, iters, seed),
           "videos": point_metrics(vid.label.values, vid.prob.values, thr),
           "n_groups": int(df.group.nunique())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df = pd.read_csv(args.index)
    model, ck = load_model(args.run, device)

    val_pred = pd.read_csv(args.run / "val_predictions.csv")
    thr = threshold_at_val(df.loc[val_pred.row].label.values, val_pred.prob.values)

    te = df[df.split == "test"]
    loader = lambda tf: DataLoader(FrameDataset(te, tf), args.batch, shuffle=False,
                                   num_workers=args.workers, pin_memory=device == "cuda")
    ids, p = predict(model, loader(transforms(False)), device)
    res = te.loc[ids, ["path", "label", "group", "dataset"]].assign(prob=p)
    res.to_csv(args.run / "test_predictions.csv", index_label="row")

    report = {"run": args.run.name, "variant": ck["variant"], "seed": ck["seed"], "best_epoch": ck["epoch"],
              "val_auc": ck["val"]["auc"], "threshold_from_val": thr, "overall": summarize(res, thr, args.boot, args.seed),
              "per_dataset": {d: summarize(part, thr, args.boot, args.seed) for d, part in res.groupby("dataset")}}
    if args.robustness:
        report["robustness_auc"] = {"clean": report["overall"]["frames"]["auc"]}
        for name, (kind, level) in PERTURBATIONS.items():
            _, pp = predict(model, loader(perturbed_transform(kind, level)), device)
            report["robustness_auc"][name] = point_metrics(res.label.values, pp, thr)["auc"]
            print(name, round(report["robustness_auc"][name], 4))
    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / f"{args.run.name}.json").write_text(json.dumps(report, indent=2))
    o = report["overall"]
    print(f"{args.run.name}: frame AUC {o['frames']['auc']:.4f} {o['frames_ci95']['auc']}, "
          f"video AUC {o['videos']['auc']:.4f}, F1 {o['frames']['f1']:.4f} @ thr {thr:.3f}")


if __name__ == "__main__":
    main()
