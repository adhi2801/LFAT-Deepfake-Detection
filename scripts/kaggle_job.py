"""The experiment plan, run inside a Kaggle GPU kernel (pushed by scripts/kaggle_push.py).

Training data: Celeb-DF frames (video-level split). Celeb-DF is the only dataset here with video ids, so it is where
frame leakage matters and where the ablation is run. The two image datasets are used only as *unseen* test sets
(cross-dataset generalisation): their test splits are scored, but no model trains on them.

    ablation:  5 variants x 3 seeds, trained on celebdf, each scored on every test split; robustness for all runs
    efficiency: parameters, FLOPs, CPU/GPU latency, ONNX for every variant

Everything lands in /kaggle/working (reports/*.json, runs/*/best.pt, data/index.csv, logs).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tarfile
from pathlib import Path

INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
SEEDS = [int(s) for s in os.environ.get("LFAT_SEEDS", "0,1,2").split(",")]
VARIANTS = os.environ.get("LFAT_VARIANTS", "mobilenetv2,fft,fft_fam,mhsa,lfat").split(",")
EPOCHS = os.environ.get("LFAT_EPOCHS", "12")


def find_root(marker_parent: str, must_contain=("Real", "Fake")) -> Path:
    """First folder under /kaggle/input named `marker_parent` that has Real/ and Fake/ (any case) below it."""
    for p in sorted(INPUT.rglob(marker_parent)):
        if p.is_dir():
            names = {c.name.lower() for c in p.rglob("*") if c.is_dir()}
            if all(m.lower() in names for m in must_contain):
                return p
    raise SystemExit(f"dataset folder {marker_parent} not found under {INPUT}")


def run(*cmd: str) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=WORK)


def main() -> None:
    src = next(INPUT.rglob("repo.tar.gz"))
    with tarfile.open(src) as t:
        t.extractall(WORK / "repo")
    sys.path.insert(0, str(WORK / "repo" / "src"))
    os.environ["PYTHONPATH"] = str(WORK / "repo" / "src")
    py = sys.executable

    celeb = find_root("Celeb-DF-New")
    dfr = find_root("Dataset")                       # deepfake-and-real-images (OpenForensics-derived faces)
    k140 = find_root("real-vs-fake")                 # 140K Real and Fake Faces (StyleGAN)
    run(py, "-m", "lfat.data", "--seed", "0", "--out", "data/index.csv", "--max-frames-per-group", "40",
        "--max-groups-per-label", "6000",
        "--source", f"celebdf={celeb}:video", "--source", f"dfr={dfr}:image", "--source", f"k140={k140}:image")

    for variant in VARIANTS:
        for seed in SEEDS:
            out = f"runs/{variant}_s{seed}"
            if not (WORK / out / "best.pt").exists():
                run(py, "-m", "lfat.train", "--index", "data/index.csv", "--variant", variant, "--seed", str(seed),
                    "--train-datasets", "celebdf", "--epochs", EPOCHS, "--out", out)
            run(py, "-m", "lfat.evaluate", "--index", "data/index.csv", "--run", out, "--robustness")

    run(py, "-m", "lfat.efficiency", "--out", "reports/efficiency.json", "--onnx-dir", "onnx")
    run(py, str(WORK / "repo" / "scripts" / "summarize.py"), "--reports", "reports", "--out", "reports/summary.json")


if __name__ == "__main__":
    main()
