"""Per-cell QC fields from the released atlas obs -> cache/qc_obs.parquet.

Reads obs columns only (h5py), never X, so it runs on the login node in
minutes. Row order = atlas obs order = cache/obs.parquet order.
"""
import sys
import h5py, pandas as pd
from pathlib import Path
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem
sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S
H5 = S.atlas_path()
COLS = ["sample_id", "study_accession", "chemistry", "n_genes_by_counts", "total_counts",
        "pct_counts_mt", "pct_counts_ribo", "scrublet_score", "solo_score",
        "consensus_doublet", "decontX_contamination", "S_score", "G2M_score",
        "hpv_total_umis"]
with h5py.File(H5) as h:
    have = [c for c in COLS if c in h["obs"]]
    d = pd.DataFrame({c: read_elem(h["obs"][c]) for c in have})
    d.index = read_elem(h["obs"]["_index"]) if "_index" in h["obs"] else range(len(d))
print(d.shape, have)
d.to_parquet(S.cache_dir() / "qc_obs.parquet")
print(d.describe(include="all").T.head(20))
