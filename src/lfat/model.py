"""LFAT: Lightweight Frequency-Attention Transformer for face-forgery detection.

The design follows the project report (MobileNetV2 spatial features, a 2D FFT frequency branch, a Frequency Attention
Mechanism that re-weights the spatial channels, and a small multi-head self-attention encoder). Every component can be
switched off, so the ablation study trains the same code with one flag changed:

    spatial  MobileNetV2 (ImageNet) -> 1280 x 7 x 7 feature map
    freq     grayscale -> |FFT| (log, centred) -> low frequencies masked out -> small CNN -> global descriptor
    fam      descriptor -> MLP -> sigmoid channel weights that scale the 1280 spatial channels   (needs freq)
    attn     49 spatial tokens (+ 1 frequency token if freq) -> 1x1 projection -> 2-layer transformer encoder -> CLS
    head     LayerNorm -> Linear -> one logit (P(fake) = sigmoid(logit))

With attn off the head reads the global-average-pooled map (plus the frequency descriptor if freq is on), so
`LFAT(freq=False, fam=False, attn=False)` is exactly the fine-tuned MobileNetV2 baseline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from lfat.frequency import fft_log_magnitude


@dataclass
class LFATConfig:
    freq: bool = True             # frequency branch
    fam: bool = True              # frequency attention on the spatial channels (requires freq)
    attn: bool = True             # transformer encoder over tokens
    pretrained: bool = True       # ImageNet MobileNetV2
    d_model: int = 192
    depth: int = 2
    heads: int = 4
    mlp_ratio: float = 2.0
    freq_dim: int = 128
    highpass_radius: float = 0.1  # fraction of the half-size of the spectrum masked out around DC
    dropout: float = 0.1

    def __post_init__(self):
        if self.fam and not self.freq:
            raise ValueError("fam needs the frequency branch (freq=True)")

    @property
    def name(self) -> str:
        if not (self.freq or self.attn):
            return "mobilenetv2"
        parts = ["mnv2"] + (["fft"] if self.freq else []) + (["fam"] if self.fam else []) + (["mhsa"] if self.attn else [])
        return "+".join(parts)


class FrequencyEncoder(nn.Module):
    """1 x H x W log-magnitude spectrum -> `dim`-d global frequency descriptor."""

    def __init__(self, dim: int):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(cout),
                                 nn.ReLU(inplace=True))

        self.net = nn.Sequential(block(1, 16), block(16, 32), block(32, 64), block(64, dim),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return self.net(spec)


class FrequencyAttention(nn.Module):
    """Channel weights for the spatial map from the frequency descriptor (squeeze-excitation driven by the spectrum)."""

    def __init__(self, freq_dim: int, channels: int, reduction: int = 4):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(freq_dim, channels // reduction), nn.ReLU(inplace=True),
                                 nn.Linear(channels // reduction, channels), nn.Sigmoid())

    def forward(self, fmap: torch.Tensor, desc: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.mlp(desc)
        return fmap * w[:, :, None, None], w


class LFAT(nn.Module):
    SPATIAL_CHANNELS = 1280

    def __init__(self, cfg: LFATConfig | None = None, **overrides):
        super().__init__()
        cfg = cfg or LFATConfig(**overrides)
        self.cfg = cfg
        from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

        weights = MobileNet_V2_Weights.IMAGENET1K_V2 if cfg.pretrained else None
        self.backbone = mobilenet_v2(weights=weights).features
        c = self.SPATIAL_CHANNELS
        self.freq_enc = FrequencyEncoder(cfg.freq_dim) if cfg.freq else None
        self.fam = FrequencyAttention(cfg.freq_dim, c) if cfg.fam else None
        if cfg.attn:
            self.proj = nn.Conv2d(c, cfg.d_model, 1)
            self.freq_token = nn.Linear(cfg.freq_dim, cfg.d_model) if cfg.freq else None
            self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d_model))
            n_tokens = 1 + 49 + (1 if cfg.freq else 0)
            self.pos = nn.Parameter(torch.zeros(1, n_tokens, cfg.d_model))
            nn.init.trunc_normal_(self.pos, std=0.02)
            nn.init.trunc_normal_(self.cls, std=0.02)
            layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.heads, int(cfg.d_model * cfg.mlp_ratio),
                                               dropout=cfg.dropout, activation="gelu", batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, cfg.depth)
            head_in = cfg.d_model
        else:
            head_in = c + (cfg.freq_dim if cfg.freq else 0)
        self.head = nn.Sequential(nn.LayerNorm(head_in), nn.Dropout(0.3), nn.Linear(head_in, 1))

    def forward(self, x: torch.Tensor, return_maps: bool = False):
        """x: ImageNet-normalised RGB, B x 3 x 224 x 224. Returns logits (B,), or (logits, extras) for analysis."""
        cfg = self.cfg
        fmap = self.backbone(x)                                    # B x 1280 x 7 x 7
        extras: dict[str, torch.Tensor] = {}
        desc = None
        if cfg.freq:
            spec = fft_log_magnitude(x, cfg.highpass_radius)       # B x 1 x 224 x 224
            desc = self.freq_enc(spec)
            if cfg.fam:
                fmap, w = self.fam(fmap, desc)
                extras["channel_weights"] = w
        extras["fmap"] = fmap
        if cfg.attn:
            tokens = self.proj(fmap).flatten(2).transpose(1, 2)    # B x 49 x d
            seq = [self.cls.expand(len(x), -1, -1), tokens]
            if cfg.freq:
                seq.append(self.freq_token(desc)[:, None, :])
            z = self.encoder(torch.cat(seq, 1) + self.pos)
            feat = z[:, 0]
        else:
            feat = fmap.mean((2, 3))
            if cfg.freq:
                feat = torch.cat([feat, desc], 1)
        logits = self.head(feat).squeeze(1)
        return (logits, extras) if return_maps else logits


def build(cfg: dict | LFATConfig) -> LFAT:
    return LFAT(cfg if isinstance(cfg, LFATConfig) else LFATConfig(**cfg))


def config_dict(model: LFAT) -> dict:
    return asdict(model.cfg)
