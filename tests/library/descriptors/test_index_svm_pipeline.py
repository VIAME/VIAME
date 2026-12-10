"""Use the shipped SVM pipeline on both on-disk search index layouts."""
import csv
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest


@pytest.mark.parametrize("compact", [False, True])
def test_apply_indexed_svm(tmp_path, compact):
    database = tmp_path / "database"
    database.mkdir()
    models = tmp_path / "category_models"
    models.mkdir()
    (models / "fish.svm").write_text(
        "svm_type c_svc\nkernel_type linear\nnr_class 2\ntotal_sv 2\nrho 0\n"
        "label 1 -1\nprobA -1\nprobB 0\nnr_sv 1 1\nSV\n1 1:1\n-1 1:-1\n")
    (database / "input_list_tracks.csv").write_text(
        "1,a.jpg,0,10,20,40,60,1,0,fish,1\n2,b.jpg,1,12,21,42,61,1,0,fish,1\n")
    vectors = ["0, ", "0, "] if compact else ["2,2 2", "2,-2 -2"]
    (database / "input_list_descriptors.csv").write_text(
        f"a,example,1,1,{vectors[0]},1,0 1750000000000000 10 20 40 60\n"
        f"b,example,1,2,{vectors[1]},1,1 1750000001000000 12 21 42 61\n")
    if compact:
        # Order differs from the CSV. Array rows are keyed by UID.
        np.save(database / "input_list_descriptors.npy",
                np.array([[-2, -2], [2, 2]], dtype=np.float32))
        (database / "input_list_uids.txt").write_text("b\na\n")
    pipe = Path(os.environ["VIAME_INSTALL"]) / "configs/pipelines/database_apply_svm_models_file.pipe"
    subprocess.run(["viame", "runner", str(pipe)], cwd=tmp_path, check=True, timeout=30)
    with (tmp_path / "svm_detections.csv").open() as output:
        rows = list(csv.reader(line for line in output if not line.startswith("#")))
    assert [r[2] for r in rows] == ["0", "1"]
    assert [r[-2] for r in rows] == ["fish", "fish"]
    assert float(rows[0][-1]) > 0.95
    assert float(rows[1][-1]) < 0.05
