import json

import nibabel as nib
import numpy as np
import pytest

from fppcnet.data import make_splits, read_csv, write_csv
from fppcnet.engine import load_config, predict, train_fold


def test_two_stage_training_checkpoint_and_independent_inference(tmp_path):
    # Entirely synthetic images/labels exercise orchestration, not performance.
    rows = []
    rng = np.random.default_rng(42)
    for cls in range(3):
        for patient in range(20):
            pid = f"{cls}{patient:02d}"
            path = tmp_path / f"{pid}.nii"
            nib.save(nib.Nifti1Image(rng.uniform(0.1, 2, (18, 18, 18)).astype(np.float32), np.eye(4)), path)
            rows.append(dict(path=str(path), patient_id=pid, scan_id=pid, label=cls,
                             role="development", variant="primary", status="ok"))
    manifest = tmp_path / "development.csv"
    write_csv(manifest, rows)
    splits = tmp_path / "splits"
    make_splits(manifest, splits, confirm_patient_ids=True)
    cfg = load_config("configs/smoke.json")
    cfg["data"]["size"] = 18
    cfg["model"]["stem_kernel"] = 3
    cfg["training"].update(lim_batch_size=3, gim_batch_size=3)
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    result = train_fold(cfg_path, splits, 0, tmp_path / "runs", device="cpu")
    checkpoint = result["checkpoint"]
    history = json.loads((tmp_path / "runs/fold_0/history.json").read_text())
    assert [r["stage"] for r in history] == ["lim", "gim"]
    test_predictions = predict(checkpoint, splits / "fold_0/test.csv", tmp_path / "independent.csv", device="cpu")
    assert len(test_predictions) == len(read_csv(splits / "fold_0/test.csv"))
    with pytest.raises(ValueError, match="overlaps"):
        predict(checkpoint, splits / "fold_0/lim_train.csv", tmp_path / "leak.csv", device="cpu")
