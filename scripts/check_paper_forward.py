"""A real-volume forward check of the full manuscript-sized architecture.

No training checkpoint or diagnostic claims are produced.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from fppcnet.data import PETDataset, read_csv
from fppcnet.engine import autocast_dtype, load_config, resolve_device, seed_everything
from fppcnet.model import FPPCNet, ModelConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/paper_text.json")
    p.add_argument("--manifest", default="artifacts/data_audit/labeled_primary.csv")
    p.add_argument("--out", default="artifacts/paper_forward.json")
    args = p.parse_args()
    seed_everything(42)
    cfg = load_config(args.config)
    device = resolve_device()
    print("Initializing manuscript-sized model", flush=True)
    model = FPPCNet(ModelConfig(**cfg["model"])).to(device).eval()
    x = PETDataset(read_csv(args.manifest)[:1], **cfg["data"])[0]["image"][None].to(device)
    print("Running full forward pass", flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode(), torch.autocast(device_type=device.type,
            dtype=autocast_dtype(device), enabled=device.type == "cuda"):
        result = model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    assert torch.isfinite(result["probabilities"]).all()
    assert torch.allclose(result["probabilities"].sum(1), torch.ones(1, device=device), atol=1e-4)
    report = {"status": "passed", "config": args.config, "device": str(device),
              "parameters": sum(p.numel() for p in model.parameters()),
              "input_shape": list(x.shape), "feature_shapes": result["feature_shapes"],
              "token_shapes": result["token_shapes"], "fusion_branches": result["fusion_branches"],
              "network_only_inference_seconds_single_observation": time.perf_counter() - start,
              "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else None,
              "note": "Random initialization; real volume forward only. Not trained weights, not diagnostic accuracy, not a timing benchmark."}
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
