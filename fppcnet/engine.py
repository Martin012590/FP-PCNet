"""Two-stage fitting, checkpointed inference, and real-image functional checks."""
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import (CLASSES, PETDataset, assert_disjoint, read_csv,
                   validate_partition_rows, write_csv)
from .metrics import diagnostic_metrics, evaluate_rows
from .model import FPPCNet, ModelConfig, self_distillation_loss


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # No silent claim of bitwise reproducibility on all CUDA kernels.
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(8, torch.get_num_threads()))


def resolve_device(name="auto"):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


def autocast_dtype(device):
    return (torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
            else torch.float16)


def loader(rows, cfg, batch, workers=0, shuffle=False, cache=None):
    return DataLoader(PETDataset(rows, **cfg["data"], cache=cache), batch_size=batch,
                      shuffle=shuffle, num_workers=workers, pin_memory=torch.cuda.is_available())


def save_checkpoint(path, model, config, provenance):
    # CPU tensor state is portable and can be loaded with weights_only=True.
    payload = {"state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
               "config": config, "provenance": provenance,
               "class_order": list(CLASSES)}
    torch.save(payload, path)


def load_checkpoint(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("class_order") != list(CLASSES):
        raise ValueError("Checkpoint class order does not match MSA, PD, PSP")
    model = FPPCNet(ModelConfig(**ckpt["config"]["model"]))
    model.load_state_dict(ckpt["state_dict"], strict=True)
    return model.to(device), ckpt


@torch.no_grad()
def collect_predictions(model, batches, device, stage="full", amp=False):
    model.eval()
    rows = []
    for batch in batches:
        x = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype(device), enabled=amp and device.type == "cuda"):
            result = model(x, stage=stage)
            probs = (result["logits"][-1].float().softmax(-1) if stage == "lim"
                     else result["probabilities"])
        for i, p in enumerate(probs.cpu().numpy()):
            rows.append({"patient_id": batch["patient_id"][i], "scan_id": batch["scan_id"][i],
                         "label": int(batch["label"][i]), "prediction": CLASSES[int(p.argmax())],
                         **{f"p_{c}": float(v) for c, v in zip(CLASSES, p)}})
    return rows


def patient_val_f1(predictions):
    from .metrics import aggregate_patients
    rows = aggregate_patients(predictions)
    y = [r["label"] for r in rows]
    probs = [[r[f"p_{c}"] for c in CLASSES] for r in rows]
    return diagnostic_metrics(y, probs)[0]["macro_f1"]


def train_fold(config_path, split_dir, fold, out, device="auto", cache=None):
    config = load_config(config_path)
    settings = config["training"]
    seed_everything(settings.get("seed", 42) + fold)
    device = resolve_device(device)
    split_dir, out = Path(split_dir), Path(out) / f"fold_{fold}"
    metadata = json.loads((split_dir / "split_metadata.json").read_text(encoding="utf-8"))
    parts = {name: read_csv(split_dir / f"fold_{fold}" / f"{name}.csv")
             for name in ("lim_train", "gim_train", "val", "test")}
    for rows in parts.values():
        validate_partition_rows(rows)
        if not rows:
            raise ValueError("Empty split")
        if {r.get("role") for r in rows} != {"development"}:
            raise ValueError("Training accepts development partitions only")
    assert_disjoint(*parts.values())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    provenance = {"fold": fold, "split_metadata": metadata, "functional_check_only": False,
                  "training_patient_ids": sorted({r["patient_id"] for n in ("lim_train", "gim_train") for r in parts[n]}),
                  "validation_patient_ids": sorted({r["patient_id"] for r in parts["val"]}),
                  "used_scan_ids": sorted({r["scan_id"] for n in ("lim_train", "gim_train", "val") for r in parts[n]}),
                  "used_voxel_hashes": sorted({r["voxel_sha256"] for n in ("lim_train", "gim_train", "val") for r in parts[n] if r.get("voxel_sha256")}),
                  "split_csv_sha256": {n: hashlib.sha256((split_dir / f"fold_{fold}" / f"{n}.csv").read_bytes()).hexdigest() for n in parts},
                  "torch_version": str(torch.__version__), "device": str(device)}
    # Only the active stage is resident on GPU during LIM training.
    model = FPPCNet(ModelConfig(**config["model"]))
    if device.type == "cuda":
        # Optimizing the GIM requires FP32 weights, gradients and two Adam
        # moment tensors. This is a conservative minimum, before activations.
        free, _ = torch.cuda.mem_get_info(device)
        minimum = (sum(p.numel() for p in model.gim.parameters()) * 16 +
                   sum(p.numel() for p in model.lim.parameters()) * 4)
        if minimum > free:
            raise RuntimeError(
                f"GIM training alone needs at least {minimum / 1024**3:.2f} GiB "
                f"for weights/gradients/Adam states, before activations; available "
                f"GPU memory is {free / 1024**3:.2f} GiB. Use a larger GPU, "
                "CPU training, or an explicitly reduced config such as compact.json.")
    model.lim.to(device)
    amp = settings.get("amp", True) and device.type == "cuda"
    val_loader = loader(parts["val"], config, 1, settings.get("workers", 0), cache=cache)
    history = []
    for stage in ("lim", "gim"):
        if stage == "lim":
            model.lim.requires_grad_(True)
            model.gim.requires_grad_(False)
            params = model.lim.parameters()
        else:
            model.freeze_lim()
            model.gim.to(device).requires_grad_(True)
            params = model.gim.parameters()
        optimizer = torch.optim.Adam(params, lr=settings["lr"],
                                     weight_decay=settings.get("weight_decay", 0.0))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
        scaler = torch.cuda.amp.GradScaler(enabled=amp and autocast_dtype(device) == torch.float16, init_scale=128.0)
        train_loader = loader(parts[f"{stage}_train"], config, settings[f"{stage}_batch_size"],
                              settings.get("workers", 0), shuffle=True, cache=cache)
        accumulation = settings.get("accumulation", 1)
        if accumulation < 1:
            raise ValueError("accumulation must be >= 1")
        best, stale, best_weights = -1.0, 0, None
        for epoch in range(settings[f"{stage}_epochs"]):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss, samples = 0.0, 0
            for step, batch in enumerate(train_loader):
                x, y = batch["image"].to(device), batch["label"].to(device)
                with torch.autocast(device_type=device.type, dtype=autocast_dtype(device), enabled=amp):
                    result = model(x, stage=stage)
                    if stage == "lim":
                        loss = self_distillation_loss(result, y, settings.get("alpha", 0.5),
                            settings.get("hint_weight", 0.5), settings.get("temperature", 1.0),
                            settings.get("self_distillation", True))
                    else:
                        loss = torch.stack([F.cross_entropy(q, y) for q in result["gim_logits"]]).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite {stage} loss")
                # Last partial accumulation group uses its actual number of batches.
                group_start = (step // accumulation) * accumulation
                divisor = min(accumulation, len(train_loader) - group_start)
                scaler.scale(loss / divisor).backward()
                if (step + 1) % accumulation == 0 or step + 1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0,
                                                   error_if_nonfinite=True)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                running_loss += float(loss.detach()) * len(y)
                samples += len(y)
            predictions = collect_predictions(model, val_loader, device, stage, amp)
            score = patient_val_f1(predictions)
            scheduler.step(score)
            record = {"stage": stage, "epoch": epoch + 1, "loss": running_loss / samples,
                      "val_patient_macro_f1": score, "lr": optimizer.param_groups[0]["lr"]}
            history.append(record)
            print(json.dumps(record), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            if score > best:
                best, stale = score, 0
                active = model.lim if stage == "lim" else model.gim
                best_weights = {k: v.detach().cpu().clone() for k, v in active.state_dict().items()}
            else:
                stale += 1
            if stale >= settings.get("patience", 15):
                break
        if best_weights is None:
            raise ValueError("Stage must have at least one epoch")
        (model.lim if stage == "lim" else model.gim).load_state_dict(best_weights)
        provenance[f"{stage}_best_validation_macro_f1"] = best
        # Retain only active stage weights on CPU, not a duplicate GPU graph.
        del best_weights, optimizer, scheduler, scaler
        if device.type == "cuda":
            torch.cuda.empty_cache()
    provenance["completed_stages"] = ["lim", "gim"]
    save_checkpoint(out / "model.pt", model, config, provenance)
    predictions = collect_predictions(model, loader(parts["test"], config, 1, cache=cache), device, amp=amp)
    write_csv(out / "test_predictions.csv", predictions)
    report = evaluate_rows(predictions, out / "test_metrics")
    report["split_metadata"] = metadata
    (out / "test_metrics" / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"fold": fold, "metrics": report["metrics"], "checkpoint": str(out / "model.pt")}


def predict(checkpoint_path, manifest, out, device="auto", cache=None, allow_seen=False):
    device = resolve_device(device)
    model, ckpt = load_checkpoint(checkpoint_path, device)
    rows = read_csv(manifest)
    if not rows:
        raise ValueError("Empty inference manifest")
    provenance = ckpt["provenance"]
    used = set(provenance.get("training_patient_ids", [])) | set(provenance.get("validation_patient_ids", []))
    used_scans = set(provenance.get("used_scan_ids", []))
    used_hashes = set(provenance.get("used_voxel_hashes", []))
    overlap = [r for r in rows if r["patient_id"] in used or r["scan_id"] in used_scans or
               (r.get("voxel_sha256") and r["voxel_sha256"] in used_hashes)]
    if overlap and not allow_seen:
        raise ValueError("Inference manifest overlaps training/validation. Use an independent set; "
                         "--allow-seen is for debugging only.")
    if any(r.get("variant", "primary") != "primary" or r.get("status", "ok") != "ok" for r in rows):
        raise ValueError("Inference manifest must contain valid primary images only")
    predictions = collect_predictions(model, loader(rows, ckpt["config"], 1, cache=cache), device,
                                      amp=device.type == "cuda")
    write_csv(out, predictions)
    Path(str(out) + ".metadata.json").write_text(json.dumps({
        "checkpoint": str(Path(checkpoint_path).resolve()), "provenance": provenance,
        "seen_input_rows": len(overlap), "allow_seen": allow_seen,
        "functional_check_only": provenance.get("functional_check_only", False),
        "note": "Functional-check or seen-case predictions must not be reported as diagnostic validation."
    }, indent=2), encoding="utf-8")
    return predictions


def smoke(config_path, manifest, out, device="auto"):
    """One real image, one LIM update, one GIM update, inference and reload."""
    config = load_config(config_path)
    seed_everything(42)
    device = resolve_device(device)
    rows = read_csv(manifest)
    row = next(r for r in rows if int(r["label"]) >= 0 and r.get("variant", "primary") == "primary")
    batch = PETDataset([row], **config["data"])[0]
    x = batch["image"][None].to(device)
    y = torch.tensor([batch["label"]], device=device)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = FPPCNet(ModelConfig(**config["model"])).to(device)
    amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp and autocast_dtype(device) == torch.float16, init_scale=128.0)
    losses = {}
    if amp:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for stage in ("lim", "gim"):
        if stage == "gim":
            model.freeze_lim()
        params = model.lim.parameters() if stage == "lim" else model.gim.parameters()
        opt = torch.optim.Adam(params, lr=1e-4)
        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype(device), enabled=amp):
            result = model(x, stage)
            loss = (self_distillation_loss(result, y) if stage == "lim" else
                    torch.stack([F.cross_entropy(q, y) for q in result["gim_logits"]]).mean())
        if not torch.isfinite(loss):
            raise FloatingPointError("Smoke loss is non-finite")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        active = model.lim if stage == "lim" else model.gim
        grads = [p.grad for p in active.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise FloatingPointError("Missing or non-finite gradients")
        scaler.step(opt)
        scaler.update()
        losses[stage] = float(loss.detach())
        del opt, result, grads
        model.zero_grad(set_to_none=True)
    model.eval()
    if amp:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=autocast_dtype(device), enabled=amp):
        result = model(x)
    if amp:
        torch.cuda.synchronize()
    inference_ms = (time.perf_counter() - t0) * 1000
    probabilities = result["probabilities"].cpu()
    if not torch.allclose(probabilities.sum(-1), torch.ones(1), atol=1e-4):
        raise ValueError("Probabilities do not sum to one")
    provenance = {"functional_check_only": True, "completed_stages": ["one_lim_step", "one_gim_step"],
                  "training_patient_ids": [row["patient_id"]], "validation_patient_ids": [],
                  "used_scan_ids": [row["scan_id"]], "used_voxel_hashes": [row.get("voxel_sha256", "")]}
    checkpoint_path = out / "FUNCTIONAL_CHECK_ONLY.pt"
    save_checkpoint(checkpoint_path, model, config, provenance)
    param_count = sum(p.numel() for p in model.parameters())
    peak = torch.cuda.max_memory_allocated() / 1024 ** 2 if amp else None
    feature_shapes, token_shapes = result["feature_shapes"], result["token_shapes"]
    del result, model
    if amp:
        torch.cuda.empty_cache()
    restored, _ = load_checkpoint(checkpoint_path, device)
    restored.eval()
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=autocast_dtype(device), enabled=amp):
        reloaded = restored(x)["probabilities"].cpu()
    if not torch.allclose(probabilities, reloaded, atol=2e-4, rtol=2e-4):
        raise AssertionError("Checkpoint reload changed predictions")
    report = {"status": "passed", "functional_check_only": True,
              "config": str(config_path), "device": str(device), "parameters": param_count,
              "input_shape": list(x.shape), "feature_shapes": feature_shapes, "token_shapes": token_shapes,
              "losses": losses, "checkpoint_reload_matches": True,
              "network_only_inference_ms_single_observation": inference_ms,
              "peak_cuda_allocated_mib": peak, "elapsed_s": time.perf_counter() - start,
              "note": "One image and one optimizer update per stage. NOT trained diagnostic weights or accuracy validation."}
    (out / "smoke_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return report
