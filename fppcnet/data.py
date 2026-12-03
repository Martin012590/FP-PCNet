"""Read-only source inventory, grouped splits and volume loading."""
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from torch.nn import functional as F
from torch.utils.data import Dataset

CLASSES = ("MSA", "PD", "PSP")
LABELS = {"MSA": 0, "IPD": 1, "PD": 1, "PSP": 2}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scan_identity(path):
    name = Path(path).name.removesuffix(".gz").removesuffix(".nii").removesuffix(".hdr")
    name = re.sub(r"^r(?=\d)", "", name)
    # Conservative candidate grouping only. The user must confirm the naming rule.
    return name, name.split("-")[0]


def audit(root, out, hash_data=True):
    root, out = Path(root).resolve(), Path(out)
    rows, issues = [], []
    for cohort in ("BlindTestOverall", "BlindTestBaseline", "BlindTestFollowup"):
        folder = root / cohort
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        paths = sorted(p for p in folder.rglob("*") if p.is_file() and
                       (p.name.endswith(".nii.gz") or p.suffix.lower() in (".nii", ".hdr")))
        for path in paths:
            scan, patient = scan_identity(path)
            variant = "resliced" if path.parent.name.startswith("r_") else "primary"
            label = LABELS.get(path.parent.name.removeprefix("r_"), -1)
            row = {"path": str(path), "patient_id": patient, "scan_id": scan,
                   "cohort": cohort, "label": label,
                   "diagnosis": CLASSES[label] if label >= 0 else "unknown",
                   "variant": variant,
                   "role": "internal_test" if cohort == "BlindTestOverall" else "unassigned",
                   "shape": "", "spacing": "", "orientation": "", "voxel_sha256": "",
                   "status": "ok"}
            try:
                if path.suffix.lower() == ".hdr" and not path.with_suffix(".img").exists():
                    raise ValueError("Missing paired .img")
                img = nib.load(path)
                row.update(shape="x".join(map(str, img.shape)),
                           spacing="x".join(f"{x:g}" for x in img.header.get_zooms()),
                           orientation="".join(nib.aff2axcodes(img.affine)))
                if len(img.shape) != 3:
                    raise ValueError(f"Expected 3-D volume, got {img.shape}")
                if hash_data:
                    a = np.asarray(img.dataobj, dtype="<f4")
                    if not np.isfinite(a).all():
                        raise ValueError("Non-finite image voxels")
                    if not np.any(a > 0):
                        raise ValueError("Image has no positive uptake")
                    row["voxel_sha256"] = hashlib.sha256(a.tobytes(order="C")).hexdigest()
            except Exception as exc:
                row["status"] = "error"
                issues.append({"scan_id": scan, "cohort": cohort, "error": str(exc)})
            rows.append(row)
    write_csv(out / "inventory.csv", rows)
    primary = [r for r in rows if r["variant"] == "primary" and r["status"] == "ok"]
    # No inferred labels for longitudinal images: diagnosis may change at follow-up.
    write_csv(out / "labeled_primary.csv", [r for r in primary if r["label"] >= 0])
    write_csv(out / "unlabeled.csv", [r for r in primary if r["label"] < 0])
    by_patient = defaultdict(list)
    by_hash = defaultdict(list)
    for r in primary:
        by_patient[r["patient_id"]].append(r)
        if r["voxel_sha256"]:
            by_hash[r["voxel_sha256"]].append(r)
    overlap = [{"patient_id": k, "cohorts": sorted({r["cohort"] for r in v}),
                "scan_ids": [r["scan_id"] for r in v]}
               for k, v in by_patient.items() if len({r["cohort"] for r in v}) > 1]
    conflicts = [{"patient_id": k, "labels": sorted({r["label"] for r in v if r["label"] >= 0})}
                 for k, v in by_patient.items() if len({r["label"] for r in v if r["label"] >= 0}) > 1]
    report = {
        "source_root": str(root), "patient_id_rule": "filename before first hyphen; NEEDS CONFIRMATION",
        "records": len(rows), "primary_records": len(primary),
        "counts": dict(Counter(f'{r["cohort"]}/{r["variant"]}/{r["diagnosis"]}' for r in rows)),
        "primary_unique_candidate_patients": len(by_patient),
        "cross_cohort_candidate_patient_overlap": overlap, "diagnostic_conflicts": conflicts,
        "identical_voxel_groups": [[{k: r[k] for k in ("scan_id", "cohort", "patient_id")}
                                     for r in v] for v in by_hash.values() if len(v) > 1],
        "errors": issues,
        "warnings": ["r_ images are alternate representations, never additional patients.",
                     "Overall matches a 330-case internal test cohort; no original training or German cohort identified.",
                     "Observed MSA=60, PD=211, PSP=59 differs from paper MSA=61, PD=211, PSP=58.",
                     "Baseline/Followup labels are unknown; no diagnostic label was inferred.",
                     "Image headers alone do not establish MNI registration, smoothing or brain masking.",
                     "Analyze orientation may be inferred by nibabel rather than recorded unambiguously."]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {k: report[k] for k in ("records", "primary_records", "counts", "primary_unique_candidate_patients")}
    summary.update(overlapping_candidate_patients=len(overlap), label_conflicts=len(conflicts),
                   identical_voxel_groups=len(report["identical_voxel_groups"]), errors=len(issues))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return report


def validate_partition_rows(rows):
    seen_scan, seen_path, labels, voxel_patient = set(), set(), {}, {}
    for r in rows:
        if int(r["label"]) not in range(3):
            raise ValueError("Training/splitting requires known labels 0,1,2")
        if r.get("variant", "primary") != "primary" or r.get("status", "ok") != "ok":
            raise ValueError("Only valid primary images may enter a partition")
        if r["path"] in seen_path or r["scan_id"] in seen_scan:
            raise ValueError("Duplicate path or scan ID in manifest")
        seen_path.add(r["path"])
        seen_scan.add(r["scan_id"])
        pid, label = r["patient_id"], int(r["label"])
        if pid in labels and labels[pid] != label:
            raise ValueError(f"Conflicting diagnoses within patient {pid}; adjudication required")
        labels[pid] = label
        digest = r.get("voxel_sha256")
        if digest:
            if digest in voxel_patient and voxel_patient[digest] != pid:
                raise ValueError("Identical voxel data assigned to different patient IDs")
            voxel_patient[digest] = pid


def assert_disjoint(*partitions):
    seen_patients, seen_scans, seen_hashes = set(), set(), set()
    for part in partitions:
        patients = {r["patient_id"] for r in part}
        scans = {r["scan_id"] for r in part}
        hashes = {r["voxel_sha256"] for r in part if r.get("voxel_sha256")}
        if patients & seen_patients or scans & seen_scans or hashes & seen_hashes:
            raise ValueError("Patient/scan/identical-voxel leakage across partitions")
        seen_patients |= patients
        seen_scans |= scans
        seen_hashes |= hashes


def _patient_split(rows, fraction, seed):
    by_id = {r["patient_id"]: int(r["label"]) for r in rows}
    ids = sorted(by_id)
    a, b = train_test_split(ids, test_size=fraction, random_state=seed,
                            stratify=[by_id[i] for i in ids])
    a, b = set(a), set(b)
    return ([r for r in rows if r["patient_id"] in a],
            [r for r in rows if r["patient_id"] in b])


def make_splits(manifest, out, folds=5, seed=42, validation_fraction=0.15,
                exploratory=False, confirm_patient_ids=False):
    if not confirm_patient_ids:
        raise ValueError("Confirm patient IDs using --confirm-patient-ids after checking their naming rule")
    rows = read_csv(manifest)
    validate_partition_rows(rows)
    roles = {r.get("role", "unassigned") for r in rows}
    if roles != {"development"} and not exploratory:
        raise ValueError("Manifest is not development-only. Do not train on internal/external tests. "
                         "For an explicitly exploratory rebuild only, use --exploratory.")
    if exploratory:
        rows = [dict(r, role="development", original_role=r.get("role", "unassigned")) for r in rows]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "development.csv", rows)
    kfold = StratifiedGroupKFold(folds, shuffle=True, random_state=seed)
    for fold, (train, test) in enumerate(kfold.split(rows, [int(r["label"]) for r in rows],
                                                     [r["patient_id"] for r in rows])):
        pool = [rows[i] for i in train]
        heldout = [rows[i] for i in test]
        train_pool, val = _patient_split(pool, validation_fraction, seed + fold)
        lim, gim = _patient_split(train_pool, 0.5, seed + 100 + fold)
        assert_disjoint(lim, gim, val, heldout)
        for name, part in (("lim_train", lim), ("gim_train", gim), ("val", val), ("test", heldout)):
            write_csv(out / f"fold_{fold}" / f"{name}.csv", part)
    metadata = {"folds": folds, "seed": seed, "exploratory": exploratory,
                "patient_id_rule_confirmed": True, "validation_fraction": validation_fraction,
                "lim_gim_patient_overlap": False,
                "warning": "Exploratory cross-validation on reused internal test data; NOT reproduction of paper test accuracy"
                if exploratory else "Grouped development cross-validation, not external validation"}
    (out / "split_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


class PETDataset(Dataset):
    def __init__(self, rows, size=70, normalization="positive_mean", canonical=True, cache=None):
        self.rows = rows
        self.size, self.normalization, self.canonical = size, normalization, canonical
        self.cache = Path(cache) if cache else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row["path"])
        stat = path.stat()
        signature = [str(path.resolve()), stat.st_size, stat.st_mtime_ns, self.size,
                     self.normalization, self.canonical, "preprocess-v1"]
        if path.suffix == ".hdr":
            s = path.with_suffix(".img").stat()
            signature += [s.st_size, s.st_mtime_ns]
        key = hashlib.sha256(json.dumps(signature).encode()).hexdigest()
        cached = self.cache / f"{key}.npy" if self.cache else None
        if cached and cached.exists():
            x = torch.from_numpy(np.load(cached, allow_pickle=False))
        else:
            img = nib.load(path)
            if len(img.shape) != 3:
                raise ValueError("Expected a 3-D PET volume")
            if self.canonical:
                img = nib.as_closest_canonical(img)
            a = img.get_fdata(dtype=np.float32)
            if not np.isfinite(a).all():
                raise ValueError(f"Non-finite voxels: {path.name}")
            mask = a > 0
            if not mask.any():
                raise ValueError(f"No positive voxels: {path.name}")
            if self.normalization == "positive_mean":
                # Proxy normalization, NOT brain-mask-based SUVR.
                a = a / a[mask].mean()
            elif self.normalization == "positive_zscore":
                vals = a[mask]
                a = np.where(mask, (a - vals.mean()) / max(float(vals.std()), 1e-6), 0)
            elif self.normalization != "none":
                raise ValueError("Unknown normalization")
            # Canonical array axes are X,Y,Z; torch Conv3d uses D,H,W = Z,Y,X.
            x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 1, 0)))[None, None]
            x = F.interpolate(x, (self.size,) * 3, mode="trilinear", align_corners=False)[0]
            if cached:
                # Atomic replacement permits separate dataloader processes.
                import os
                tmp = cached.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("wb") as f:
                    np.save(f, x.numpy())
                tmp.replace(cached)
        return {"image": x, "label": int(row["label"]),
                "patient_id": row["patient_id"], "scan_id": row["scan_id"]}
