"""Deployment cost of every variant, measured the same way: parameters, FLOPs (one 224 x 224 image), model size,
batch-1 latency on CPU and GPU (median and p95 over timed runs after warm-up), and an ONNX export.

    python -m lfat.efficiency --out reports/efficiency.json [--onnx-dir models/onnx]

Latency depends on the machine, so the report records the CPU and GPU it was measured on. FLOPs and parameters do
not, which is why they are the numbers to compare across papers.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

from lfat.model import LFAT, LFATConfig
from lfat.train import VARIANTS


def count_flops(model: torch.nn.Module, x: torch.Tensor) -> int:
    with FlopCounterMode(display=False) as fc:
        model(x)
    return int(fc.get_total_flops())


@torch.no_grad()
def latency_ms(model: torch.nn.Module, x: torch.Tensor, runs: int, warmup: int = 10) -> dict:
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(runs):
        if x.is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x)
        if x.is_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {"p50": round(statistics.median(times), 2), "p95": round(times[int(0.95 * (len(times) - 1))], 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reports/efficiency.json"))
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (a typical laptop / edge budget)")
    ap.add_argument("--onnx-dir", type=Path, default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    x = torch.randn(1, 3, 224, 224)
    rows = {}
    for name, flags in VARIANTS.items():
        model = LFAT(LFATConfig(**flags, pretrained=False)).eval()
        params = sum(p.numel() for p in model.parameters())
        row = {"params_m": round(params / 1e6, 3), "size_mb_fp32": round(params * 4 / 2 ** 20, 2),
               "gflops": round(count_flops(model, x) / 1e9, 3),
               "cpu_ms": latency_ms(model, x, args.runs)}
        if torch.cuda.is_available():
            row["gpu_ms"] = latency_ms(model.cuda(), x.cuda(), args.runs)
            model.cpu()
        if args.onnx_dir:
            args.onnx_dir.mkdir(parents=True, exist_ok=True)
            path = args.onnx_dir / f"{name}.onnx"
            torch.onnx.export(model, x, path, input_names=["image"], output_names=["logit"], opset_version=17,
                              dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}}, dynamo=False)
            row["onnx_mb"] = round(path.stat().st_size / 2 ** 20, 2)
        rows[name] = row
        print(name, row)
    meta = {"cpu": platform.processor() or platform.machine(), "threads": args.threads, "batch": 1, "input": "224x224",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, "torch": torch.__version__}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"meta": meta, "variants": rows}, indent=2))


if __name__ == "__main__":
    main()
