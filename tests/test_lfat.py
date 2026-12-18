import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from lfat.data import FrameDataset, build_index, check_no_leak, group_split, transforms, video_id
from lfat.frequency import fft_log_magnitude, highpass_mask
from lfat.model import LFAT, LFATConfig
from lfat.stats import grouped_bootstrap, paired_auc_diff, point_metrics, threshold_at_val
from lfat.train import VARIANTS


# ---------- model ----------
@pytest.mark.parametrize("variant", list(VARIANTS))
def test_every_variant_gives_one_logit_per_image(variant):
    model = LFAT(LFATConfig(**VARIANTS[variant], pretrained=False)).eval()
    with torch.no_grad():
        logits, extras = model(torch.randn(2, 3, 224, 224), return_maps=True)
    assert logits.shape == (2,) and torch.isfinite(logits).all()
    assert extras["fmap"].shape == (2, 1280, 7, 7)
    assert ("channel_weights" in extras) == VARIANTS[variant]["fam"]


def test_baseline_variant_is_plain_mobilenetv2():
    base = LFAT(LFATConfig(**VARIANTS["mobilenetv2"], pretrained=False))
    full = LFAT(LFATConfig(**VARIANTS["lfat"], pretrained=False))
    assert base.freq_enc is None and base.fam is None and not hasattr(base, "encoder")
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(full) > n(base)  # LFAT adds parameters to MobileNetV2; it cannot be the smaller model


def test_fam_without_frequency_branch_is_rejected():
    with pytest.raises(ValueError):
        LFATConfig(freq=False, fam=True)


def test_fam_weights_are_in_unit_interval():
    model = LFAT(LFATConfig(pretrained=False)).eval()
    with torch.no_grad():
        _, extras = model(torch.randn(1, 3, 224, 224), return_maps=True)
    w = extras["channel_weights"]
    assert w.shape == (1, 1280) and (w >= 0).all() and (w <= 1).all()


# ---------- frequency ----------
def test_highpass_mask_removes_centre_only():
    m = highpass_mask(64, 64, 0.1)
    assert m[32, 32] == 0 and m[0, 0] == 1 and m.mean() > 0.95


def test_spectrum_is_standardised_and_sees_high_frequency_pattern():
    smooth = torch.zeros(1, 3, 224, 224)
    checker = smooth.clone()
    checker[..., ::2, ::2] = 2.0  # up-sampling checkerboard, the classic GAN artefact
    s, c = fft_log_magnitude(smooth), fft_log_magnitude(checker)
    assert s.shape == (1, 1, 224, 224)
    assert abs(float(c.mean())) < 1e-4 and abs(float(c.std()) - 1) < 1e-2
    # the checkerboard puts energy at the Nyquist corners of the centred spectrum
    assert c[0, 0, 0, 0] > c[0, 0, 60:160, 60:160].mean() + 3


# ---------- data ----------
def test_video_id_parsing():
    from pathlib import Path
    assert video_id(Path("d0_id16_0002frame10.jpg")) == "d0_id16_0002"
    assert video_id(Path("00101frame0.jpg")) == "00101"
    assert video_id(Path("id3_0005_frame_7.png")) == "id3_0005"
    assert video_id(Path("random_face.jpg")) is None


def _fake_dataset(root, n_videos=10, frames=5):
    for label in ("Real", "Fake"):
        d = root / label
        d.mkdir(parents=True)
        for v in range(n_videos):
            for f in range(frames):
                Image.new("RGB", (32, 32), (v * 20, f * 40, 100 if label == "Fake" else 0)).save(
                    d / f"{label[0]}{v:03d}frame{f}.jpg")


def test_index_never_puts_one_video_in_two_splits(tmp_path):
    _fake_dataset(tmp_path)
    df = build_index([("toy", tmp_path, "video")], seed=0)
    assert len(df) == 100 and df.group.nunique() == 20
    check_no_leak(df)
    assert set(df.split) == {"train", "val", "test"}
    assert df.groupby("split").label.nunique().min() == 2  # both classes in every split


def test_split_is_seeded_and_changes_with_seed(tmp_path):
    _fake_dataset(tmp_path)
    a = build_index([("toy", tmp_path, "video")], seed=0).split.tolist()
    b = build_index([("toy", tmp_path, "video")], seed=0).split.tolist()
    c = build_index([("toy", tmp_path, "video")], seed=1).split.tolist()
    assert a == b and a != c


def test_leak_check_catches_a_frame_level_split():
    df = pd.DataFrame({"group": ["v1", "v1", "v2"], "label": [1, 1, 0], "split": ["train", "test", "val"]})
    with pytest.raises(AssertionError):
        check_no_leak(df)


def test_max_frames_per_group_caps_long_videos(tmp_path):
    _fake_dataset(tmp_path, frames=9)
    df = build_index([("toy", tmp_path, "video")], seed=0, max_frames_per_group=3)
    assert df.groupby("group").size().max() == 3


def test_dataset_keeps_row_order_so_predictions_line_up(tmp_path):
    _fake_dataset(tmp_path, n_videos=2, frames=2)
    df = build_index([("toy", tmp_path, "video")], seed=0)
    ds = FrameDataset(df, transforms(False, 32))
    assert [int(ds[i][2]) for i in range(len(ds))] == list(df.index)
    assert [float(ds[i][1]) for i in range(len(ds))] == df.label.astype(float).tolist()


# ---------- stats ----------
def test_point_metrics_on_known_confusion():
    y = np.array([1, 1, 1, 0, 0])
    p = np.array([0.9, 0.8, 0.2, 0.7, 0.1])
    m = point_metrics(y, p, 0.5)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)


def test_grouped_bootstrap_ci_is_wider_than_frame_bootstrap_for_correlated_frames():
    rng = np.random.default_rng(0)
    rows = []
    for g in range(40):
        lab, base = g % 2, rng.normal(0.5 + 0.1 * (g % 2), 0.15)
        rows += [{"group": f"v{g}", "label": lab, "prob": float(np.clip(base + rng.normal(0, 0.01), 0, 1))}
                 for _ in range(25)]
    df = pd.DataFrame(rows)
    grouped = grouped_bootstrap(df, 0.5, iters=300, seed=0, keys=("auc",))["auc"]
    naive = pd.DataFrame({"group": [f"f{i}" for i in range(len(df))], "label": df.label, "prob": df.prob})
    frame = grouped_bootstrap(naive, 0.5, iters=300, seed=0, keys=("auc",))["auc"]
    assert grouped[1] - grouped[0] > 2 * (frame[1] - frame[0])


def test_threshold_from_val_balances_classes():
    y = np.array([0] * 90 + [1] * 10)
    p = np.concatenate([np.linspace(0, 0.6, 90), np.linspace(0.5, 1, 10)])
    t = threshold_at_val(y, p)
    assert point_metrics(y, p, t)["balanced_accuracy"] > 0.9


def test_paired_difference_detects_the_better_model():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(60), 5)
    y = (groups % 2).astype(int)
    good = np.clip(y * 0.6 + rng.normal(0.2, 0.15, len(y)), 0, 1)
    bad = np.clip(y * 0.1 + rng.normal(0.45, 0.2, len(y)), 0, 1)
    a = pd.DataFrame({"group": groups, "label": y, "prob": good})
    b = pd.DataFrame({"group": groups, "label": y, "prob": bad})
    out = paired_auc_diff(a, b, iters=200)
    assert out["diff"] > 0 and out["ci95"][0] > 0 and out["p_le_0"] < 0.05


def test_group_split_fractions_are_respected():
    df = pd.DataFrame({"group": [f"g{i}" for i in range(100)], "label": [i % 2 for i in range(100)]})
    s = group_split(df, (0.7, 0.15, 0.15), seed=0).value_counts()
    assert s["train"] == 70 and s["val"] == 16 and s["test"] == 14
