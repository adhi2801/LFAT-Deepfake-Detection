"""Run scripts/kaggle_job.py on a free Kaggle GPU.

Packs the committed source (git archive HEAD) into a private Kaggle dataset and pushes a private GPU script kernel
with it and the three public face datasets attached.

    python scripts/kaggle_push.py                 # start the full plan
    python scripts/kaggle_push.py --status
    python scripts/kaggle_push.py --fetch         # outputs -> kaggle_out/
    LFAT_SEEDS=0 LFAT_VARIANTS=mobilenetv2,lfat python scripts/kaggle_push.py   # a smaller plan
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_SLUG, KERNEL_SLUG = "lfat-src", "lfat-experiments"
DATASETS = ["mogpgo/celeb-df-new", "manjilkarki/deepfake-and-real-images", "xhlulu/140k-real-and-fake-faces"]


def push_source(api, user: str, stage: Path) -> None:
    subprocess.run(["git", "archive", "--format=tar.gz", "-o", str(stage / "repo.tar.gz"), "HEAD"], cwd=ROOT, check=True)
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    (stage / "dataset-metadata.json").write_text(json.dumps({"title": SRC_SLUG, "id": f"{user}/{SRC_SLUG}",
                                                             "licenses": [{"name": "other"}]}))
    try:
        api.dataset_status(f"{user}/{SRC_SLUG}")
        api.dataset_create_version(str(stage), version_notes=f"source @ {sha}", quiet=True)
    except Exception as e:  # noqa: BLE001 - the Kaggle client raises several types for "no such dataset"
        print(f"no existing {SRC_SLUG} ({type(e).__name__}: {e}); creating it")
        api.dataset_create_new(str(stage), public=False, quiet=True)
    for _ in range(60):  # a kernel started before the version is processed would run the old source
        try:
            if str(api.dataset_status(f"{user}/{SRC_SLUG}")).lower() == "ready":
                break
        except Exception as e:  # noqa: BLE001 - keep polling through transient API errors, but say so
            print(f"waiting for {SRC_SLUG}: {type(e).__name__}: {e}")
        time.sleep(5)
    print(f"source @ {sha} -> {user}/{SRC_SLUG}")


def push_kernel(api, user: str, stage: Path) -> None:
    job = (ROOT / "scripts" / "kaggle_job.py").read_text(encoding="utf-8")
    env = {k: os.environ[k] for k in ("LFAT_SEEDS", "LFAT_VARIANTS", "LFAT_EPOCHS") if k in os.environ}
    header = "".join(f"import os; os.environ[{k!r}] = {v!r}\n" for k, v in env.items())
    (stage / "kaggle_job.py").write_text(header + job, encoding="utf-8")
    (stage / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{KERNEL_SLUG}", "title": KERNEL_SLUG, "code_file": "kaggle_job.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{user}/{SRC_SLUG}", *DATASETS]}))
    resp = api.kernels_push(str(stage))
    if getattr(resp, "error", None):
        raise SystemExit(f"kernel push failed: {resp.error}")
    print(f"kernel started: https://www.kaggle.com/code/{user}/{KERNEL_SLUG}")


def main() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    args = ap.parse_args()
    api = KaggleApi()
    api.authenticate()
    user = api.get_config_value("username")
    if args.status:
        print(api.kernels_status(f"{user}/{KERNEL_SLUG}"))
    elif args.fetch:
        out = ROOT / "kaggle_out"
        shutil.rmtree(out, ignore_errors=True)
        api.kernels_output(f"{user}/{KERNEL_SLUG}", path=str(out))
        print(f"outputs in {out}")
    else:
        with tempfile.TemporaryDirectory() as s, tempfile.TemporaryDirectory() as k:
            push_source(api, user, Path(s))
            push_kernel(api, user, Path(k))


if __name__ == "__main__":
    main()
