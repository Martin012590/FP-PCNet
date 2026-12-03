import argparse
import json
from pathlib import Path

import torch

from .data import audit, make_splits, read_csv, write_csv
from .engine import load_config, predict, smoke, train_fold
from .metrics import evaluate_rows
from .model import FPPCNet, ModelConfig


def main():
    parser = argparse.ArgumentParser(description="FP-PCNet research implementation")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("audit", help="Inventory originals without modifying images")
    p.add_argument("--root", required=True)
    p.add_argument("--out", default="artifacts/data_audit")
    p.add_argument("--skip-voxel-hashes", action="store_true")
    p = sub.add_parser("split", help="Grouped development-only five-fold splits")
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", default="artifacts/splits")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--validation-fraction", type=float, default=0.15)
    p.add_argument("--exploratory", action="store_true",
                   help="Explicit reuse of test-origin data as development; invalidates original test claims")
    p.add_argument("--confirm-patient-ids", action="store_true")
    p = sub.add_parser("inspect", help="Parameter and theoretical tensor report; no large allocation")
    p.add_argument("--config", default="configs/paper_text.json")
    p.add_argument("--out", default=None)
    p = sub.add_parser("smoke", help="Functional check on one actual volume, two backward passes")
    p.add_argument("--config", default="configs/smoke.json")
    p.add_argument("--manifest", default="artifacts/data_audit/labeled_primary.csv")
    p.add_argument("--out", default="artifacts/smoke")
    p.add_argument("--device", default="auto")
    p = sub.add_parser("train", help="Sequential LIM then GIM; evaluate held-out fold once")
    p.add_argument("--config", default="configs/paper_text.json")
    p.add_argument("--splits", required=True)
    p.add_argument("--fold", default="0", help="0-based fold index or all")
    p.add_argument("--out", default="runs/paper")
    p.add_argument("--cache", default="artifacts/cache")
    p.add_argument("--device", default="auto")
    p = sub.add_parser("predict", help="Inference from an existing checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", default="artifacts/predictions.csv")
    p.add_argument("--device", default="auto")
    p.add_argument("--cache", default="artifacts/cache")
    p.add_argument("--allow-seen", action="store_true")
    p = sub.add_parser("evaluate", help="Patient-level confusion matrix and bootstrap CIs")
    p.add_argument("--predictions", required=True)
    p.add_argument("--out", default="artifacts/evaluation")
    p.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if args.command == "audit":
        audit(args.root, args.out, hash_data=not args.skip_voxel_hashes)
    elif args.command == "split":
        make_splits(args.manifest, args.out, args.folds, args.seed, args.validation_fraction,
                    args.exploratory, args.confirm_patient_ids)
    elif args.command == "inspect":
        config = load_config(args.config)
        cfg = ModelConfig(**config["model"])
        with torch.device("meta"):
            model = FPPCNet(cfg)
        parameters = sum(p.numel() for p in model.parameters())
        spatial = config["data"]["size"] - cfg.stem_kernel + 1
        report = {"config": args.config, "parameters": parameters,
                  "lim_parameters": sum(p.numel() for p in model.lim.parameters()),
                  "gim_parameters": sum(p.numel() for p in model.gim.parameters()),
                  "fp32_weight_gib": parameters * 4 / 1024 ** 3,
                  "fp32_adam_weights_grad_two_moments_gib_lower_bound": parameters * 16 / 1024 ** 3,
                  "feature_shapes_BCDHW": [["B", c] + [spatial // 2 ** i] * 3 for i, c in enumerate(cfg.channels)],
                  "token_shapes_BND": [["B", cfg.grid ** 3 if cfg.tokenization == "spatial" else c, cfg.embedding] for c in cfg.channels],
                  "fusion": cfg.fusion, "shared_transformer": cfg.shared_transformer,
                  "notes": config.get("notes"), "memory_note": "Lower bound excludes activations/CUDA workspace; LIM and GIM optimized in separate stages."}
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.command == "smoke":
        smoke(args.config, args.manifest, args.out, args.device)
    elif args.command == "train":
        meta = json.loads((Path(args.splits) / "split_metadata.json").read_text(encoding="utf-8"))
        folds = range(meta["folds"]) if args.fold == "all" else [int(args.fold)]
        reports = []
        for fold in folds:
            if not 0 <= fold < meta["folds"]:
                raise ValueError("Fold index outside generated split range")
            reports.append(train_fold(args.config, args.splits, fold, args.out, args.device, args.cache))
        if args.fold == "all":
            all_rows = []
            for fold in folds:
                all_rows.extend(read_csv(Path(args.out) / f"fold_{fold}" / "test_predictions.csv"))
            write_csv(Path(args.out) / "out_of_fold_predictions.csv", all_rows)
            result = evaluate_rows(all_rows, Path(args.out) / "out_of_fold_metrics")
            result["split_metadata"] = meta
            (Path(args.out) / "out_of_fold_metrics" / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(reports, indent=2))
    elif args.command == "predict":
        predict(args.checkpoint, args.manifest, args.out, args.device, args.cache, args.allow_seen)
    elif args.command == "evaluate":
        metadata = Path(args.predictions + ".metadata.json")
        if metadata.exists():
            source = json.loads(metadata.read_text(encoding="utf-8"))
            if source.get("functional_check_only") or source.get("seen_input_rows", 0):
                raise ValueError("Functional-check/seen-case outputs are not independent diagnostic evaluation")
        result = evaluate_rows(read_csv(args.predictions), args.out, args.bootstrap)
        print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
