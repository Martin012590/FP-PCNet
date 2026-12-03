import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from fppcnet.data import (PETDataset, assert_disjoint, make_splits, read_csv,
                         scan_identity, validate_partition_rows, write_csv)
from fppcnet.metrics import aggregate_patients, diagnostic_metrics, evaluate_rows


def record(pid, scan, label=0, **kwargs):
    return dict(path=f"{scan}.nii", patient_id=pid, scan_id=scan, label=label,
                role="development", variant="primary", status="ok", **kwargs)


def test_leakage_and_conflicts():
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint([record("1", "1-2")], [record("1", "1-4")])
    with pytest.raises(ValueError, match="Conflicting"):
        validate_partition_rows([record("1", "1-2", 0), record("1", "1-4", 1)])
    with pytest.raises(ValueError, match="leakage"):
        assert_disjoint([record("1", "a", voxel_sha256="hash")],
                        [record("2", "b", voxel_sha256="hash")])
    assert scan_identity("r102376-2.nii") == ("102376-2", "102376")


def test_grouped_folds_and_reject_original_test(tmp_path):
    rows = [record(str(c * 100 + i), f"{c * 100 + i}-{j}", c)
            for c in range(3) for i in range(20) for j in (2, 4)]
    manifest = tmp_path / "manifest.csv"
    write_csv(manifest, rows)
    make_splits(manifest, tmp_path / "splits", confirm_patient_ids=True)
    all_test = []
    for fold in range(5):
        parts = [read_csv(tmp_path / "splits" / f"fold_{fold}" / f"{n}.csv")
                 for n in ("lim_train", "gim_train", "val", "test")]
        assert_disjoint(*parts)
        assert sum(map(len, parts)) == len(rows)
        all_test += [r["scan_id"] for r in parts[-1]]
    assert len(all_test) == len(set(all_test)) == len(rows)
    for r in rows:
        r["role"] = "internal_test"
    write_csv(manifest, rows)
    with pytest.raises(ValueError, match="not development"):
        make_splits(manifest, tmp_path / "bad", confirm_patient_ids=True)


def test_volume_orientation_intensity_and_cache(tmp_path):
    a = np.ones((9, 10, 11), dtype=np.float32) * 5
    path = tmp_path / "volume.nii"
    nib.save(nib.Nifti1Image(a, np.diag([-2, 2, 2, 1])), path)
    rows = [dict(record("1", "1-2"), path=str(path))]
    ds = PETDataset(rows, size=16, cache=tmp_path / "cache")
    item = ds[0]
    assert item["image"].shape == (1, 16, 16, 16)
    assert np.allclose(item["image"].numpy(), 1)
    assert np.allclose(ds[0]["image"], item["image"])
    bad = a.copy(); bad[0, 0, 0] = np.nan
    nib.save(nib.Nifti1Image(bad, np.eye(4)), tmp_path / "bad.nii")
    with pytest.raises(ValueError, match="Non-finite"):
        PETDataset([dict(rows[0], path=str(tmp_path / "bad.nii"))])[0]


def test_patient_metrics_and_known_confusion(tmp_path):
    rows = [dict(patient_id=str(i), scan_id=f"{i}-2", label=i,
                 p_MSA=float(i == 0), p_PD=float(i == 1), p_PSP=float(i == 2)) for i in range(3)]
    rows.append(dict(rows[0], scan_id="0-4"))
    assert len(aggregate_patients(rows)) == 3
    report = evaluate_rows(rows, tmp_path, bootstrap=20)
    assert report["metrics"]["accuracy"] == 1
    assert report["metrics"]["macro_f1"] == 1
    assert report["metrics"]["multiclass_brier"] == 0
    assert report["ci95"]["accuracy"] == [1, 1]
    assert report["confusion_matrix"] == np.eye(3, dtype=int).tolist()
