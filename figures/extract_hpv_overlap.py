#!/usr/bin/env python
"""Viral UMIs by compartment, every viral UMI counted -> cache/hpv_compartment_overlap.parquet (Fig 4c).

The per-cell viral UMI tables of the cohort (the per_sample/*.tar.* archives of the release record, member <sample>_hpv_quant.csv, one row per cell and
viral gene) are summed per (sample_id, cell_barcode), joined onto the atlas cells on (sample_id, obs_name == cell_barcode) and
summed per compartment. A cell with no row has zero viral UMI. "Overlap" is the counting rule of that table: a UMI that maps to
overlapping viral genes is a row of each, so the totals are larger than the conservative per-gene counts of extract_atlas.py
(hpv_compartment.parquet), which count a UMI once.

Columns: comp (compartment, spaces not underscores), umis (all viral UMIs), pos (cells with at least one), n (cells), and the three
percentages umi_share, pos_share and pos_rate (= pos / n * 100) that Fig 4c recomputes itself.

Needs cache/obs.parquet (extract_atlas.py), whose rows are the atlas cells in atlas order; the atlas obs index (cell barcodes) is read
with h5py and the row alignment is checked on sample_id.
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S


def per_cell_umis(quant_dir: Path) -> pd.DataFrame:
    """sample_id, cell_barcode, umi_count (summed over viral genes) of every *_hpv_quant.csv."""
    files = sorted(quant_dir.glob("*_hpv_quant.csv"))
    if not files:
        raise FileNotFoundError(f"no *_hpv_quant.csv in {quant_dir}: check the per_sample/ archives (`python scripts/fetch_inputs.py --dest $HNSCOPE_INPUTS_DIR --only fig4`)")
    frames = [d for d in (pd.read_csv(f, usecols=["sample_id", "cell_barcode", "umi_count"]) for f in files) if len(d)]
    q = pd.concat(frames, ignore_index=True)
    return q.groupby(["sample_id", "cell_barcode"], as_index=False).umi_count.sum()


def by_compartment(cells: pd.DataFrame, percell: pd.DataFrame) -> pd.DataFrame:
    """cells: sample_id, obs_name, comp (one row per atlas cell); percell: sample_id, cell_barcode, umi_count."""
    m = cells.merge(percell, left_on=["sample_id", "obs_name"], right_on=["sample_id", "cell_barcode"], how="left")
    m["umi_count"] = m.umi_count.fillna(0)
    g = m.groupby("comp").agg(umis=("umi_count", "sum"), pos=("umi_count", lambda s: int((s > 0).sum())), n=("umi_count", "size"))
    g = g.reset_index()
    g["umi_share"] = g.umis / g.umis.sum() * 100
    g["pos_share"] = g.pos / g.pos.sum() * 100
    g["pos_rate"] = g.pos / g.n * 100
    return g


def main():
    cache = S.cache_dir()
    obs = pd.read_parquet(cache / "obs.parquet", columns=["sample_id", "compartment"])
    with h5py.File(S.atlas_path(), "r") as f:
        names = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["obs/_index"][:]])
        g = f["obs/sample_id"]
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]])
        sample = cats[g["codes"][:]]
    if len(names) != len(obs) or not (sample == obs.sample_id.astype(str).values).all():
        raise SystemExit("cache/obs.parquet is not row-aligned with the atlas (sample_id differs): rebuild it with extract_atlas.py")
    cells = pd.DataFrame({"sample_id": sample, "obs_name": names,
                          "comp": obs.compartment.astype(str).str.replace("_", " ").values})
    out = by_compartment(cells, per_cell_umis(S.hpv_quant_dir()))
    out.to_parquet(cache / "hpv_compartment_overlap.parquet")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
