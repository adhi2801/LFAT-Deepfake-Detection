"""Frequency-domain input for the LFAT frequency branch.

Generators and face-swap blending leave periodic, high-frequency traces (up-sampling checkerboards, blending seams)
that are easier to see in the amplitude spectrum than in pixels. The spectrum is computed on the GPU inside the model,
so the data pipeline, augmentations and robustness tests act on ordinary images and the frequency view always matches
the pixels the spatial branch sees.
"""
from __future__ import annotations

import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_LUMA = (0.299, 0.587, 0.114)


def to_gray(x: torch.Tensor) -> torch.Tensor:
    """ImageNet-normalised B x 3 x H x W -> grayscale B x 1 x H x W in [0, 1]."""
    mean = x.new_tensor(IMAGENET_MEAN)[None, :, None, None]
    std = x.new_tensor(IMAGENET_STD)[None, :, None, None]
    rgb = (x * std + mean).clamp(0, 1)
    return (rgb * x.new_tensor(_LUMA)[None, :, None, None]).sum(1, keepdim=True)


def highpass_mask(h: int, w: int, radius: float, device=None) -> torch.Tensor:
    """1 outside a disc of `radius` (fraction of the half-size) around the centred DC term, 0 inside."""
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    r = torch.sqrt(((yy - h // 2) / (h / 2)) ** 2 + ((xx - w // 2) / (w / 2)) ** 2)
    return (r > radius).float()


def fft_log_magnitude(x: torch.Tensor, highpass_radius: float = 0.1) -> torch.Tensor:
    """log(1 + |FFT|) of the grayscale image, centred, low frequencies zeroed, standardised per image."""
    gray = to_gray(x.float())
    spec = torch.fft.fftshift(torch.fft.fft2(gray, norm="ortho"), dim=(-2, -1))
    mag = torch.log1p(spec.abs())
    if highpass_radius > 0:
        mag = mag * highpass_mask(*mag.shape[-2:], highpass_radius, device=mag.device)
    mu = mag.mean((-2, -1), keepdim=True)
    sd = mag.std((-2, -1), keepdim=True).clamp_min(1e-6)
    return ((mag - mu) / sd).to(x.dtype)
