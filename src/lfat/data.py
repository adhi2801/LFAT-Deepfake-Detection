"""Frame index, leakage-free splits and the PyTorch dataset.

The original notebook shuffled individual frames into train / valid / test. Consecutive frames of one video are nearly
identical, so the test set then contains near-copies of training images and the accuracy measures memory, not
detection. Here every frame is assigned a *group* (its source video, parsed from the file name) and whole groups are
split, seeded, stratified by label. Datasets without videos (e.g. 140K Real and Fake Faces, one StyleGAN image per
face) use each image as its own group.

Index format (CSV): path, label (1 = fake), group, dataset, split.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
FAKE_DIRS = {"fake", "fakes", "manipulated", "deepfake"}
REAL_DIRS = {"real", "reals", "original", "pristine"}
# Celeb-DF-New: d0_id16_0002frame10.jpg (fake), 00101frame0.jpg (real) -> group = everything before "frame<n>"
FRAME_RE = re.compile(r"^(?P<video>.+?)[_-]?frame[_-]?\d+$", re.IGNORECASE)


def video_id(path: Path) -> str | None:
    m = FRAME_RE.match(path.stem)
    return m.group("video") if m else None


def label_of(path: Path, root: Path) -> int | None:
    for part in path.relative_to(root).parts[:-1][::-1]:
        p = part.lower()
        if p in FAKE_DIRS:
            return 1
        if p in REAL_DIRS:
            return 0
    return None


def scan(root: Path, dataset: str, grouping: str = "video") -> pd.DataFrame:
    """All images under `root` with a Real/Fake parent folder. grouping: video (parse the file name) | image."""
    rows = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue
        y = label_of(p, root)
        if y is None:
            continue
        vid = video_id(p) if grouping == "video" else None
        if grouping == "video" and vid is None:
            raise ValueError(f"cannot parse a video id from {p.name}; use --grouping image if frames are independent")
        group = f"{dataset}/{'fake' if y else 'real'}/{vid or p.relative_to(root).as_posix()}"
        rows.append({"path": p.as_posix(), "label": y, "group": group, "dataset": dataset})
    if not rows:
        raise ValueError(f"no labelled images under {root}")
    return pd.DataFrame(rows)


def group_split(df: pd.DataFrame, fractions=(0.7, 0.15, 0.15), seed: int = 0) -> pd.Series:
    """Assign whole groups to train / val / test, separately per label so both classes keep the ratios."""
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype=object)
    for _, part in df.groupby("label"):
        groups = np.array(sorted(part.group.unique()))
        rng.shuffle(groups)
        n = len(groups)
        n_tr, n_va = round(fractions[0] * n), round(fractions[1] * n)
        assign = {g: "train" for g in groups[:n_tr]} | {g: "val" for g in groups[n_tr:n_tr + n_va]} | \
                 {g: "test" for g in groups[n_tr + n_va:]}
        split.loc[part.index] = part.group.map(assign)
    return split


def check_no_leak(df: pd.DataFrame) -> None:
    per_group = df.groupby("group").split.nunique()
    leaked = per_group[per_group > 1]
    if len(leaked):
        raise AssertionError(f"{len(leaked)} groups appear in more than one split, e.g. {leaked.index[0]}")


def build_index(sources: list[tuple[str, Path, str]], seed: int, fractions=(0.7, 0.15, 0.15),
                max_frames_per_group: int | None = None, max_groups_per_label: int | None = None) -> pd.DataFrame:
    """sources: (dataset name, root folder, grouping). max_frames_per_group caps frames per video, evenly spaced,
    so long videos do not dominate training or the test metric. max_groups_per_label keeps a seeded random subset
    of groups per class (for very large image datasets such as 140K faces)."""
    parts = []
    rng = np.random.default_rng(seed)
    for name, root, grouping in sources:
        d = scan(root, name, grouping)
        if max_groups_per_label:
            keep = np.concatenate([rng.permutation(sorted(p.group.unique()))[:max_groups_per_label]
                                   for _, p in d.groupby("label")])
            d = d[d.group.isin(keep)]
        if max_frames_per_group:
            d = cap_per_group(d, max_frames_per_group)
        d = d.reset_index(drop=True)
        d["split"] = group_split(d, fractions, seed)
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    check_no_leak(df)
    return df


def cap_per_group(d: pd.DataFrame, k: int) -> pd.DataFrame:
    """Keep at most k evenly spaced rows per group, in their original order. Written without groupby.apply,
    which drops the grouping column in pandas 3 (and with it the column the leakage check needs)."""
    pos = d.groupby("group").cumcount().to_numpy()
    size = d.groupby("group")["group"].transform("size").to_numpy()
    keep = np.zeros(len(d), dtype=bool)
    for n in np.unique(size):
        picks = set(np.linspace(0, n - 1, min(n, k)).astype(int).tolist())
        rows = size == n
        keep[rows] = np.isin(pos[rows], list(picks))
    return d[keep]


class FrameDataset:
    """Index rows -> (tensor, label, row id). Rows keep their order, so predictions line up with the index
    (the bug in the original notebook came from a shuffled test generator)."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df.path.tolist()
        self.labels = df.label.to_numpy(np.float32)
        self.ids = df.index.to_numpy()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        from PIL import Image

        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), self.labels[i], self.ids[i]


def transforms(train: bool, size: int = 224):
    from torchvision import transforms as T

    from lfat.frequency import IMAGENET_MEAN, IMAGENET_STD

    norm = [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if not train:
        return T.Compose([T.Resize((size, size)), *norm])
    # No JPEG / blur augmentation here on purpose: robustness to them is *measured* afterwards (lfat.robustness).
    return T.Compose([T.RandomResizedCrop(size, scale=(0.8, 1.0), ratio=(0.9, 1.1)), T.RandomHorizontalFlip(),
                      T.ColorJitter(0.2, 0.2, 0.1, 0.02), *norm])


def main() -> None:
    ap = argparse.ArgumentParser(description="Build a leakage-free frame index (CSV).")
    ap.add_argument("--source", action="append", required=True,
                    help="name=folder[:video|image], repeatable, e.g. celebdf=/data/Celeb-DF-New:video")
    ap.add_argument("--out", type=Path, default=Path("data/index.csv"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-frames-per-group", type=int, default=None)
    ap.add_argument("--max-groups-per-label", type=int, default=None)
    args = ap.parse_args()
    sources = []
    for s in args.source:
        name, rest = s.split("=", 1)
        folder, _, grouping = rest.rpartition(":") if rest.endswith((":video", ":image")) else (rest, "", "video")
        sources.append((name, Path(folder), grouping or "video"))
    df = build_index(sources, args.seed, max_frames_per_group=args.max_frames_per_group,
                     max_groups_per_label=args.max_groups_per_label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    summary = df.groupby(["dataset", "split", "label"]).agg(frames=("path", "size"), groups=("group", "nunique"))
    print(summary.to_string())


if __name__ == "__main__":
    main()
