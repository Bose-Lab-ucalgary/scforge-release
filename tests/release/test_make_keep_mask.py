"""release/finish_atlas/make_keep_mask.py: the UMAP keep-mask drops exactly the cells with no marker signal and no annotator agreement."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "release" / "finish_atlas" / "make_keep_mask.py"


def _atlas(path: Path) -> None:
    str_dt = h5py.string_dtype()
    with h5py.File(path, "w") as f:
        obs = f.create_group("obs")
        obs.create_dataset("marker_score_max", data=np.array([0.0, 0.0, 1.5, 0.0, 2.0]))
        obs.create_dataset("n_methods_agree", data=np.array([0, 1, 0, 0, 3]))
        obs.create_dataset("sample_id", data=np.array(["s1", "s1", "s2", "s2", "s2"], dtype=object), dtype=str_dt)
        obs.create_dataset("study_accession", data=np.array(["a", "a", "b", "b", "b"], dtype=object), dtype=str_dt)


def test_only_cells_with_no_marker_signal_and_no_agreement_are_dropped(tmp_path):
    atlas = tmp_path / "a.h5ad"
    _atlas(atlas)
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, str(SCRIPT), str(atlas), str(out)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    keep = np.load(out / "keep_mask.npy")
    assert keep.tolist() == [False, True, True, False, True]          # cells 0 and 3: marker_score_max == 0 and n_methods_agree == 0
    assert not (out / "labels.npz").exists() and not (out / "full_umap").exists()


def test_usage_is_printed_without_arguments():
    done = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
    assert done.returncode != 0 and "ATLAS.h5ad OUTDIR" in (done.stderr + done.stdout)


def test_a_atlas_without_study_accession_is_fine(tmp_path):
    atlas = tmp_path / "a.h5ad"
    _atlas(atlas)
    with h5py.File(atlas, "a") as f:
        del f["obs"]["study_accession"]
    done = subprocess.run([sys.executable, str(SCRIPT), str(atlas), str(tmp_path / "o")], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert np.load(tmp_path / "o" / "keep_mask.npy").sum() == 3
