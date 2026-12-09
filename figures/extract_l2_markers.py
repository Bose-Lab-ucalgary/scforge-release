"""Level-2 subtype marker expression -> cache/l2_markers.parquet (Fig 6 dot plot).

Same streaming pattern as extract_atlas.py (counts_raw in 10k-row blocks,
only the marker columns kept), grouped by obs.l2_subtype instead of the
compartment. mean_expr = mean log1p(raw counts); pct = % of cells > 0.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S
import h5py, numpy as np, pandas as pd

ATLAS = S.atlas_path()
CACHE = S.cache_dir()

# defining marker from l2_composition.csv first, then canonical companions
MARKERS = {
    "CD4_T_cell": ["IL7R", "CD4", "CCR7"],
    "CD8_T_cell": ["CD8A", "CD8B", "GZMK"],
    "Treg": ["FOXP3", "IL2RA", "CTLA4"],
    "Exhausted_CD8": ["PDCD1", "HAVCR2", "LAG3"],
    "NK_CD56dim": ["FCGR3A", "GNLY", "KLRF1"],
    "B_cell": ["MS4A1", "CD79A", "BANK1"],
    "Plasma_cell": ["MZB1", "JCHAIN", "SDC1"],
    "Monocyte": ["FCN1", "S100A8", "VCAN"],
    "Macrophage": ["CD163", "C1QA", "MRC1"],
    "Inflammatory_Macrophage_SPP1": ["SPP1", "FN1"],
    "cDC1": ["CLEC9A", "XCR1"],
    "pDC": ["LILRA4", "IRF7", "GZMB"],
    "Mast_cell": ["TPSAB1", "CPA3", "KIT"],
}


def cat(f, key):
    g = f[f"obs/{key}"]
    if isinstance(g, h5py.Group):
        cats = [c.decode() if isinstance(c, bytes) else str(c) for c in g["categories"][:]]
        return pd.Categorical.from_codes(g["codes"][:], cats)
    v = g[:]
    return np.array([x.decode() if isinstance(x, bytes) else x for x in v]) \
        if v.dtype.kind == "S" else v


with h5py.File(ATLAS, "r") as f:
    names = np.array([x.decode() if isinstance(x, bytes) else str(x) for x in f["var/_index"][:]])
    n_cells = f["layers/counts_raw"].attrs["shape"][0]
    l2 = np.asarray(cat(f, "l2_subtype")).astype(str)
    mk_list = [g for v in MARKERS.values() for g in v]
    missing = [g for g in mk_list if g not in set(names)]
    print("missing genes:", missing, flush=True)
    mk_list = [g for g in mk_list if g in set(names)]
    want = np.array(sorted({int(np.where(names == g)[0][0]) for g in mk_list}))
    keep_mask = np.zeros(len(names), dtype=bool); keep_mask[want] = True
    col_map = np.full(len(names), -1, dtype=np.int32); col_map[want] = np.arange(len(want), dtype=np.int32)
    grp = f["layers/counts_raw"]; indptr, indices, data = grp["indptr"], grp["indices"], grp["data"]
    dense = np.zeros((n_cells, len(want)), dtype=np.float32)
    BLOCK = 10_000
    for start in range(0, n_cells, BLOCK):
        stop = min(start + BLOCK, n_cells)
        p0, p1 = int(indptr[start]), int(indptr[stop])
        if p1 <= p0:
            continue
        idx = indices[p0:p1]; keep = keep_mask[idx]
        if not keep.any():
            continue
        rows = np.repeat(np.arange(start, stop, dtype=np.int64),
                         np.diff(indptr[start:stop + 1].astype(np.int64)))
        np.add.at(dense, (rows[keep], col_map[idx[keep]]), data[p0:p1][keep])
        del idx, keep, rows
        if (start // BLOCK) % 20 == 0:
            print(f"  {stop:,}/{n_cells:,}", flush=True)

rows = []
for sub in np.unique(l2):
    if sub == "NA" or sub == "nan":
        continue
    m = l2 == sub
    for gene in mk_list:
        j = int(np.where(want == int(np.where(names == gene)[0][0]))[0][0])
        vals = dense[m, j]
        rows.append({"l2_subtype": sub, "gene": gene, "n": int(m.sum()),
                     "mean_expr": float(np.log1p(vals).mean()),
                     "pct": float((vals > 0).mean() * 100)})
pd.DataFrame(rows).to_parquet(CACHE / "l2_markers.parquet")
print("done", len(rows), flush=True)
