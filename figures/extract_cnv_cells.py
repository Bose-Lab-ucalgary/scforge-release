"""Per-cell Numbat calls for the 12-sample CNV panel -> cache/cnv_cells_12.parquet.

stats/cnv_per_cell.csv is overwritten per sample by the Numbat
step, so it only ever holds the LAST sample. The per-cell obs of each
numbat_out/<sample>.cnv.h5ad is the real 12-sample table; read obs only.
"""
import glob, sys, h5py, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem
# the twelve numbat_out/<sample>.cnv.h5ad files: hosted inputs (code_inputs/numbat_out/), or the output of
# validation/numbat_12.py copied or linked there
files = sorted(glob.glob(str(S.input_file("code_inputs/numbat_out") / "*.cnv.h5ad")))
assert files, f"no numbat_out/*.cnv.h5ad under {S.inputs_dir() / 'code_inputs'}"
keep = ["sample_id", "cnv_aneuploid", "malignant_call", "consensus_coarse", "cnv_score"]
fr = []
for f in files:
    with h5py.File(f) as h:
        obs = read_elem(h["obs"])
    cols = [c for c in keep if c in obs.columns]
    d = obs[cols].copy()
    if "sample_id" not in d.columns:
        d["sample_id"] = Path(f).name.split(".")[0]
    d["cell_id"] = obs.index.astype(str)
    fr.append(d)
    print(Path(f).name, len(d), cols)
out = pd.concat(fr, ignore_index=True)
out.to_parquet(S.cache_dir() / "cnv_cells_12.parquet")
print(out.shape, out.sample_id.nunique(), "samples")
print(pd.crosstab(out.malignant_call, out.cnv_aneuploid))
