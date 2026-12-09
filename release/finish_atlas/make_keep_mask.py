#!/usr/bin/env python3
"""Define the UMAP keep-mask: drop the unclassifiable 'lace' cells (no marker signal AND no annotator agreement) that
form a filament tangle at the bottom left of the full-cohort UMAP.  Writes a full-length boolean keep_mask.npy aligned to
the atlas obs.  The atlas h5ad is only read; the mask governs the layout, the re-clustering and the marker table of
release/finish_atlas (step 1), not which cells the atlas holds.

Rule: marker_score_max == 0 and n_methods_agree == 0.

Usage: make_keep_mask.py ATLAS.h5ad OUTDIR   (writes OUTDIR/keep_mask.npy)
"""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scforge import validation_io as vio  # noqa: E402

KEEP_RULE = "marker_score_max==0 & n_methods_agree==0 (unclassifiable)"


def tofloat(v) -> np.ndarray:
    """Numbers, or text that holds a number (``"12%"``); anything else is NaN."""
    out = np.full(len(v), np.nan)
    for i, x in enumerate(v):
        try:
            out[i] = float(str(x).replace("%", "").strip())
        except (ValueError, TypeError):
            pass
    return out


def keep_mask(marker_score_max, n_methods_agree) -> np.ndarray:
    drop = (tofloat(marker_score_max) == 0) & (tofloat(n_methods_agree) == 0)
    return ~drop


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(__doc__)
    atlas, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    print(f"atlas: {atlas}; output dir: {out.resolve()}", flush=True)
    with h5py.File(atlas, "r") as f:
        msm = vio.read_obs_col(f, "marker_score_max")
        nma = vio.read_obs_col(f, "n_methods_agree")
        sid = vio.read_obs_col(f, "sample_id")
        std = vio.read_obs_col(f, "study_accession") if "study_accession" in f["obs"] else np.full(len(sid), "NA")
    keep = keep_mask(msm, nma)
    drop = ~keep
    print(f"total cells: {len(keep):,}")
    print(f"DROP (unclassifiable lace): {drop.sum():,} ({drop.mean() * 100:.2f}%)")
    print(f"KEEP: {keep.sum():,}")
    print("\ntop samples among dropped cells:")
    v, c = np.unique(sid[drop], return_counts=True)
    for i in np.argsort(-c)[:10]:
        m = sid == v[i]
        print(f"  {v[i]:14s} {std[m][0]:11s}  dropped {c[i]:6d} / {m.sum():6d} cells ({c[i] / m.sum() * 100:.0f}% of sample)")
    np.save(out / "keep_mask.npy", keep)
    print(f"\nwrote keep_mask.npy ({keep.sum():,} True)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
