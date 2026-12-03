"""Patient-aggregated diagnostic metrics and patient bootstrap intervals."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score

from .data import CLASSES, read_csv, write_csv


def aggregate_patients(rows):
    grouped = {}
    for r in rows:
        if int(r["label"]) < 0:
            continue
        grouped.setdefault(r["patient_id"], []).append(r)
    result = []
    for pid, items in sorted(grouped.items()):
        labels = {int(r["label"]) for r in items}
        if len(labels) != 1:
            raise ValueError("Patient-level diagnosis is inconsistent; adjudicate before evaluation")
        probs = np.array([[float(r[f"p_{c}"]) for c in CLASSES] for r in items]).mean(0)
        result.append({"patient_id": pid, "label": labels.pop(), "scans": len(items),
                       **{f"p_{c}": float(v) for c, v in zip(CLASSES, probs)}})
    if not result:
        raise ValueError("No labeled patients available for evaluation")
    return result


def diagnostic_metrics(y, p):
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1, atol=1e-4):
        raise ValueError("Invalid probability vectors")
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    scores = {"accuracy": float((pred == y).mean()),
              "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
              "multiclass_brier": float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1)))}
    for i, name in enumerate(CLASSES):
        tp = cm[i, i]
        fn, fp = cm[i].sum() - tp, cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        scores[f"{name}_sensitivity"] = float(tp / (tp + fn)) if tp + fn else None
        scores[f"{name}_specificity"] = float(tn / (tn + fp)) if tn + fp else None
    confidence = p.max(1)
    ece = 0.0
    for lo, hi in zip(np.linspace(0, 1, 11)[:-1], np.linspace(0, 1, 11)[1:]):
        mask = (confidence >= lo) & (confidence < hi if hi < 1 else confidence <= hi)
        if mask.any():
            ece += mask.mean() * abs((pred[mask] == y[mask]).mean() - confidence[mask].mean())
    scores["ece_10_bins"] = float(ece)
    return scores, cm


def evaluate_rows(rows, out, bootstrap=2000, seed=42):
    patients = aggregate_patients(rows)
    y = np.array([r["label"] for r in patients])
    p = np.array([[r[f"p_{c}"] for c in CLASSES] for r in patients])
    scores, cm = diagnostic_metrics(y, p)
    rng = np.random.default_rng(seed)
    draws = {k: [] for k, v in scores.items() if v is not None}
    strata = [np.flatnonzero(y == i) for i in range(3)]
    for _ in range(bootstrap):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata if len(s)])
        res, _ = diagnostic_metrics(y[idx], p[idx])
        for key in draws:
            if res[key] is not None:
                draws[key].append(res[key])
    intervals = {k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in draws.items() if v}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "patient_predictions.csv", patients)
    report = {"patients": len(patients), "labeled_scans": sum(r["scans"] for r in patients),
              "class_order": CLASSES, "class_counts": {c: int((y == i).sum()) for i, c in enumerate(CLASSES)},
              "decision_rule": "average scan probabilities within patient, then argmax",
              "metrics": scores, "ci95": intervals, "confusion_matrix": cm.tolist(),
              "bootstrap": {"replicates": bootstrap, "seed": seed, "unit": "patient",
                            "method": "class-stratified percentile bootstrap, fixed class counts"},
              "note": "CIs describe held-out sample uncertainty, not training-run uncertainty."}
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
