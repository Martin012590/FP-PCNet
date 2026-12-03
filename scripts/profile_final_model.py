"""Profile the selected FP-PCNet implementation without training it."""
import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from fppcnet.data import PETDataset, read_csv
from fppcnet.engine import load_config
from fppcnet.model import FPPCNet, ModelConfig


def count_params(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def attach_flop_hooks(model):
    counts = {"conv3d": 0, "non_transformer_linear": 0}
    handles = []
    transformer_linear_ids = {
        id(child)
        for module in model.modules() if isinstance(module, nn.TransformerEncoderLayer)
        for child in module.modules() if isinstance(child, nn.Linear)
    }

    def conv_hook(m, _inputs, output):
        kernel = m.kernel_size[0] * m.kernel_size[1] * m.kernel_size[2]
        mac_per_out = (m.in_channels // m.groups) * kernel
        counts["conv3d"] += output.numel() * mac_per_out * 2

    def linear_hook(m, _inputs, output):
        counts["non_transformer_linear"] += output.numel() * m.in_features * 2

    for mod in model.modules():
        if isinstance(mod, nn.Conv3d):
            handles.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear) and id(mod) not in transformer_linear_ids:
            handles.append(mod.register_forward_hook(linear_hook))
    return counts, handles


def run_flops(model, x, stage):
    counts, handles = attach_flop_hooks(model)
    model.eval()
    with torch.inference_mode():
        model(x, stage=stage)
    for h in handles:
        h.remove()
    return counts


def transformer_flops(cfg, batch=1):
    """Count shared Transformer matmuls analytically for each scale invocation.

    FLOPs convention counts one multiply and one add as two operations. The
    Transformer weights are shared, but its forward computation runs four times.
    """
    if cfg.tokenization == "channel":
        lengths = [c + 1 for c in cfg.channels]  # channel tokens plus CLS
    else:
        lengths = [cfg.grid ** 3 + 1] * 4
    projections = attention = ffn = 0
    for length in lengths:
        # Fused Q,K,V projections plus attention output projection.
        projections += cfg.depth * 4 * batch * length * cfg.embedding * cfg.embedding * 2
        # QK^T and attention-weighted V, summed over all attention heads.
        attention += cfg.depth * 4 * batch * length * length * cfg.embedding
        # Two feed-forward projections, each counted as multiply plus add.
        ffn += cfg.depth * batch * length * cfg.embedding * cfg.ffn * 4
    return {"token_lengths_including_cls": lengths,
            "transformer_qkv_and_output_projections": projections,
            "transformer_attention_qk_and_av": attention,
            "transformer_ffn": ffn}


def timed_inference(model, x, stage, warmup=20, repeats=60):
    model.eval()
    with torch.inference_mode():
        for _ in range(warmup):
            model(x, stage=stage)
        torch.cuda.synchronize()
        vals = []
        for _ in range(repeats):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model(x, stage=stage)
            end.record()
            end.synchronize()
            vals.append(start.elapsed_time(end))
    vals.sort()
    return {"median_ms": statistics.median(vals),
            "q1_ms": vals[int(0.25 * (len(vals) - 1))],
            "q3_ms": vals[int(0.75 * (len(vals) - 1))],
            "min_ms": vals[0], "max_ms": vals[-1],
            "warmup_runs": warmup, "timed_runs": repeats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/paper_figure.json")
    ap.add_argument("--manifest", default="artifacts/data_audit/labeled_primary.csv")
    ap.add_argument("--out", default="artifacts/final_architecture_profile.json")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for the requested latency measurement")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(2026)
    cfg_dict = load_config(args.config)
    cfg = ModelConfig(**cfg_dict["model"])
    if not cfg.shared_transformer or cfg.tokenization != "channel":
        raise ValueError("Profile config must use shared Transformer and channel tokens")
    rows = read_csv(args.manifest)
    row = next(r for r in rows if int(r["label"]) >= 0 and r.get("variant", "primary") == "primary")
    sample = PETDataset([row], **cfg_dict["data"])[0]["image"][None]
    device = torch.device("cuda")
    x = sample.to(device)
    model = FPPCNet(cfg).to(device).eval()

    print("config", args.config, flush=True)
    print("gpu", torch.cuda.get_device_name(0), flush=True)
    print("input", tuple(x.shape), "precision=float32", flush=True)
    print("parameters: counting", flush=True)
    param_full = count_params(model)
    param_lim = count_params(model.lim)
    print("FLOPs: full model", flush=True)
    flops_full = run_flops(model, x, "full")
    print("FLOPs: LIM only", flush=True)
    flops_lim = run_flops(model, x, "lim")
    print("latency: full model", flush=True)
    latency_full = timed_inference(model, x, "full")
    print("latency: LIM only", flush=True)
    latency_lim = timed_inference(model, x, "lim")

    transformer = transformer_flops(cfg)
    full_components = {**flops_full, **transformer}
    total_full = sum(v for k, v in full_components.items() if isinstance(v, int))
    total_lim = sum(flops_lim.values())
    result = {
        "status": "completed",
        "implementation": "workspace FP-PCNet code modified to shared 12-layer Transformer, channel tokens, and five MMCF output probabilities",
        "config": args.config,
        "config_sha256": hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "input_shape_BCDHW": list(x.shape),
        "input_source": "one real, labeled PET volume after the configured preprocessing; image identity omitted",
        "precision": "FP32",
        "batch_size": 1,
        "shared_transformer_calls_per_full_forward": 4,
        "mmcf_probability_outputs": 5,
        "parameters": {"full_model": param_full, "full_model_M": param_full / 1e6,
                       "lim_only": param_lim, "lim_only_M": param_lim / 1e6},
        "flops": {"convention": "2 FLOPs per multiply-add; Conv3d/Linear are counted by module hooks; shared Transformer QKV/output projections, QK^T, attention-weighted-V and FFN are counted analytically for all four scale passes; normalization, activation, pooling, interpolation, softmax and elementwise adds excluded",
                  "full_model_components": full_components, "full_model_counted": total_full,
                  "full_model_GFLOPs_counted": total_full / 1e9,
                  "lim_only_components": flops_lim, "lim_only_counted": total_lim,
                  "lim_only_GFLOPs_counted": total_lim / 1e9},
        "network_latency": {"scope": "forward only; excludes file I/O and PET preprocessing",
                            "full_model": latency_full, "lim_only": latency_lim},
        "important_limit": "These measurements describe this workspace implementation. They are not author-source-code measurements unless this code matches the final implementation used in the manuscript."
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
