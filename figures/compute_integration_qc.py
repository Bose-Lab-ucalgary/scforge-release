#!/usr/bin/env python
"""Per-covariate integration QC: is the atlas mixed on everything that ISN'T biology?

Study mixing and compartment structure are two covariates out of many. Chemistry,
sequencing depth, mitochondrial fraction and barcode quality can all drive clustering,
and a covariate that still stratifies the embedding is not mixed by the integration,
while cell type, cell cycle and HPV status are biology and retain structure.

For each covariate this computes the mean normalised Shannon entropy of that
covariate among each cell's k nearest neighbours in the embedding:

    H(covariate | kNN) / log(min(n_levels, m + 1))

1.0 = every neighbourhood holds all the levels in equal proportion; 0.0 = every neighbour
shares the cell's value (completely stratified). A neighbourhood that is a random draw from
the atlas scores the covariate's own entropy, which is below 1 when the levels differ in size,
so compare an embedding with the other
on the same spoke, not one spoke with another.

m is the number of neighbours that carry a label (m = k when none is missing). The ceiling is
capped at the size of the neighbourhood instead of n_levels, so that a 310-level covariate is
not scored against a ceiling a k-neighbour ball can never reach. The cap is m + 1, a convention and not
the achievable maximum: with more levels than neighbours the best a cell can reach is ln m, i.e.
ln m / ln(m + 1) of the ceiling (0.990 for m = 30). It only matters for covariates with more
levels than neighbours (sample, donor).

Continuous covariates are cut into quartiles so they are scored the same way.

Missing labels. Per-sample metadata (10x kit, HPV status, sex, donor, primary site,
study) is read from the release metadata table metadata.tsv, joined by sample_id
(hnscope_style.META_DIR). HPV status and sex are unlabelled for some samples. A labelled
cell is scored on its labelled neighbours alone: the neighbour distribution is
renormalised over them, the entropy is taken over the levels present among them, and the
cell needs at least MIN_LABELLED of its k neighbours labelled. min_labelled == k (every
neighbour labelled) is the last row of the sensitivity table.

Runs on a subsample (default 100,000 cells) because an exact kNN over 1.55M x 50
is not worth the wall-clock for a QC panel; the pipeline's own selection step
used the same size.

Emits cache/integration_qc.parquet (one row per embedding x covariate, the chosen
min_labelled) and cache/integration_qc_sensitivity.parquet (every min_labelled tried).
"""
import argparse
import hashlib
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S


#: A labelled cell is scored when at least this many of its k = 30 neighbours carry a
#: label: half the neighbourhood. Below that the cell would be summarised mostly by what
#: is missing, and the plug-in entropy of a handful of neighbours is biased low by about
#: (levels - 1) / (2 m) nats. The spoke is stable across 10 / 15 / 20 (see the
#: sensitivity table); 15 is the middle of that range.
MIN_LABELLED = 15
SENSITIVITY = (10, 15, 20)

#: (column, display label, kind, family, source)
#:   family "technical"  -> integration SHOULD mix it away
#:   family "biological" -> structure SHOULD survive; high entropy here is a
#:                          warning, not a win
#:   source "table"      -> per-sample metadata, read from metadata.tsv by sample_id
#:   source "obs"        -> per-cell fields of the atlas (QC metrics, annotation) and its sample_id
COVARIATES = [
    ("sample_id",              "sample",              "cat",  "technical",  "obs"),
    ("geo_series",             "study",               "cat",  "technical",  "table"),
    ("chemistry_kit",          S.KIT_TERM,            "cat",  "technical",  "table"),
    ("n_genes_by_counts",      "genes / cell",        "cont", "technical",  "obs"),
    ("total_counts",           "UMIs / cell",         "cont", "technical",  "obs"),
    ("pct_counts_mt",          "% mitochondrial",     "cont", "technical",  "obs"),
    ("pct_counts_ribo",        "% ribosomal",         "cont", "technical",  "obs"),
    ("consensus_coarse",       "cell compartment",    "cat",  "biological", "obs"),
    ("phase",                  "cell-cycle phase",    "cat",  "biological", "obs"),
    ("hpv_status",             "HPV status",          "cat",  "biological", "table"),
    ("primary_site",           "primary site",        "cat",  "biological", "table"),
    ("sex",                    "sex",                 "cat",  "biological", "table"),
    ("donor_id",               "donor",               "cat",  "biological", "table"),
]
# chemistry_kit is the 10x kit (3prime_v2, 3prime_v3, 5prime), the chemistry Cell Ranger used for
# the released matrix; the run modes SC5P-R2 / SC5P-PE are one kit. donor_id is the release rule on
# patient_id; it is taken from the table, never re-derived from the atlas patient_id.

EMBEDDINGS = {"X_scVI": "scVI", "X_harmony": "Harmony"}


def metadata_table_path():
    return S.META_DIR / "metadata.tsv"


def load_metadata():
    """metadata.tsv as strings; a blank cell stays '' (a missing label), never NaN."""
    return pd.read_csv(metadata_table_path(), sep="\t", dtype=str, keep_default_na=False)


def covariate_fingerprint(table):
    """sha256 of the table columns the spokes read (sample_id + the 'table' covariates).

    Stored in the cache so the figure can tell that integration_qc.parquet was built from the
    covariates it is now reading; a change in any other column of metadata.tsv does not move it.
    """
    cols = ["sample_id"] + [c for c, _l, _k, _f, src in COVARIATES if src == "table"]
    blob = table[cols].astype(str).sort_values("sample_id").to_csv(index=False, sep="\t")
    return hashlib.sha256(blob.encode()).hexdigest()


def table_values(sample_ids, table, column):
    """Per-cell value of a per-sample table column, joined by sample_id.

    A sample the table does not hold is an error, not a missing label: a blank is how the
    table says "not recorded", and an absent row would be a silent join failure.
    """
    if column not in table.columns:
        raise KeyError(f"metadata table has no column '{column}' -- is it the metadata table "
                       f"of the release (HNSCOPE_RELEASE_DIR, HNSCOPE_METADATA_DIR)?")
    t = table[["sample_id", column]]
    dup = t.sample_id[t.sample_id.duplicated()]
    if len(dup):
        raise ValueError(f"duplicate sample_id in the metadata table: {list(dup[:5])}")
    lut = dict(zip(t.sample_id.astype(str), t[column].astype(str)))
    ids = np.asarray(sample_ids, dtype=object)
    absent = [s for s in pd.unique(ids) if s not in lut]
    if absent:
        raise KeyError(f"{len(absent)} sample_id not in the metadata table, e.g. {absent[:5]}")
    return pd.Series(ids).map(lut).to_numpy(dtype=object)


def read_obs(f, name, sel=None):
    """One obs column of the h5ad as an array, restricted to the cells `sel`."""
    g = f["obs"][name]
    if isinstance(g, h5py.Group):
        cats = np.array([c.decode() if isinstance(c, bytes) else str(c)
                         for c in g["categories"][:]], dtype=object)
        codes = g["codes"][:]
        if sel is not None:
            codes = codes[sel]
        return np.where(codes >= 0, cats[np.clip(codes, 0, None)], "NA").astype(object)
    v = g[:]
    if sel is not None:
        v = v[sel]
    if v.dtype.kind == "S":
        return np.array([x.decode() for x in v], dtype=object)
    return v


def to_codes(values, kind):
    """Categorical -> integer codes. Continuous -> quartile codes. Missing -> -1."""
    if kind == "cont":
        v = pd.to_numeric(pd.Series(values), errors="coerce")
        q = pd.qcut(v, 4, labels=False, duplicates="drop")
        codes = q.fillna(-1).astype(int).values
    else:
        s = pd.Series(values).astype(str)
        # The categories come from the labelled values only, so the codes are 0..L-1 with no gap and
        # a missing label is -1. A placeholder level ("__NA__") would take a code between the real
        # levels whenever it sorts there, i.e. before any level that starts with a lowercase letter.
        codes = pd.Categorical(s.where(~s.isin(["nan", "NA", "None", ""]))).codes.astype(int)
    return codes


def n_levels_present(codes):
    """Number of distinct labels among the labelled cells (the missing label is not a level)."""
    codes = np.asarray(codes)
    return int(len(np.unique(codes[codes >= 0])))


def labelled_neighbours(neigh_idx, codes):
    """Number of each cell's neighbours that carry a label."""
    return (np.asarray(codes)[neigh_idx] >= 0).sum(axis=1)


def knn_entropy_per_cell(neigh_idx, codes, min_labelled, chunk=20_000):
    """H(label | labelled neighbours) / log(min(levels, m + 1)) for every cell.

    A cell is scored when it carries a label itself and at least `min_labelled` of its
    neighbours do; every other cell is NaN. m is the cell's number of labelled neighbours,
    the distribution is taken over those m only, and `levels` is the number of levels
    present in the covariate (the "+ 1" is a convention, see the module docstring).
    min_labelled == k (all neighbours). Negative codes are missing
    labels; the other codes may be any integers (they are renumbered 0..levels-1 here, because the
    counter below indexes its bins by code).
    """
    codes = np.asarray(codes)
    n, k = neigh_idx.shape
    if not 1 <= min_labelled <= k:
        raise ValueError(f"min_labelled must be in 1..k={k}, got {min_labelled}")
    valid = codes >= 0
    present, dense = np.unique(codes[valid], return_inverse=True)
    levels = len(present)
    out = np.full(n, np.nan)
    if levels < 2:
        return out
    codes = np.full(n, -1, dtype=np.int64)
    codes[valid] = dense
    assert codes.max() < levels, (int(codes.max()), levels)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        nb = codes[neigh_idx[a:b]]                          # (c, k), -1 = unlabelled
        labelled = nb >= 0
        m = labelled.sum(axis=1)
        rows = np.flatnonzero(valid[a:b] & (m >= min_labelled))
        if rows.size == 0:
            continue
        row_of = np.broadcast_to(np.arange(rows.size)[:, None], (rows.size, k))
        lab = labelled[rows]
        cnt = np.bincount((row_of[lab] * levels + nb[rows][lab]).ravel(),
                          minlength=rows.size * levels).reshape(rows.size, levels)
        m_r = m[rows]
        p = cnt / m_r[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            plogp = np.where(cnt > 0, p * np.log(p), 0.0)
        out[a + rows] = (0.0 - plogp.sum(axis=1)) / np.log(np.minimum(levels, m_r + 1))
    return out


def mean_knn_entropy(neigh_idx, codes, min_labelled=MIN_LABELLED, min_cells=100):
    """(mean entropy over the scored cells, number of cells scored)."""
    codes = np.asarray(codes)
    if (codes >= 0).sum() < min_cells:
        return float("nan"), 0
    ent = knn_entropy_per_cell(neigh_idx, codes, min_labelled)
    scored = ~np.isnan(ent)
    if not scored.any():
        return float("nan"), 0
    return float(ent[scored].mean()), int(scored.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-cells", type=int, default=100_000)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--min-labelled", type=int, default=MIN_LABELLED)
    ap.add_argument("--out", default=None, help="default: $HNSCOPE_CACHE_DIR/integration_qc.parquet")
    ap.add_argument("--sens-out", default=None, help="default: $HNSCOPE_CACHE_DIR/integration_qc_sensitivity.parquet")
    args = ap.parse_args()
    ATLAS = S.atlas_path()
    args.out = args.out or str(S.cache_dir() / "integration_qc.parquet")
    args.sens_out = args.sens_out or str(S.cache_dir() / "integration_qc_sensitivity.parquet")
    if not 1 <= args.min_labelled <= args.k:
        ap.error(f"--min-labelled must be between 1 and k={args.k}")

    meta = load_metadata()
    print(f"metadata table {metadata_table_path()} ({len(meta)} rows)")
    rng = np.random.default_rng(0)
    with h5py.File(ATLAS, "r") as f:
        n_total = f["obsm/X_scVI"].shape[0]
        sel = np.sort(rng.choice(n_total, size=min(args.n_cells, n_total),
                                 replace=False))
        print(f"subsample {len(sel):,} of {n_total:,} cells, k={args.k}, "
              f"sel sha1 {hashlib.sha1(sel.tobytes()).hexdigest()[:12]}")

        sample_id = read_obs(f, "sample_id", sel)
        cov, n_missing = {}, {}
        for col, label, kind, fam, src in COVARIATES:
            if src == "table":
                vals = table_values(sample_id, meta, col)
                if col == "chemistry_kit":
                    S.require_kits(vals, "compute_integration_qc")   # a blank kit is an error, not a missing label
                if col in f["obs"]:
                    # the atlas obs, against the metadata table (missing = "")
                    o = read_obs(f, col, sel)
                    o = np.where(np.isin(o.astype(str), ["NA", "nan", "None"]), "", o)
                    bad = int((o != vals).sum())
                    print(f"  {col}: atlas obs differs from the metadata table for "
                          f"{bad:,} of {len(sel):,} cells")
                    if col == "geo_series" and bad:
                        raise RuntimeError("atlas geo_series disagrees with metadata.tsv")
            else:
                if col not in f["obs"]:
                    print(f"  MISSING obs['{col}'] -- skipped")
                    continue
                vals = sample_id if col == "sample_id" else read_obs(f, col, sel)
            cov[col] = to_codes(vals, kind)
            n_missing[col] = int((cov[col] < 0).sum())

        embs = {key: f[f"obsm/{key}"][:][sel] for key in EMBEDDINGS}

    rows, sens = [], []
    provenance = dict(meta_table=str(metadata_table_path()), meta_fingerprint=covariate_fingerprint(meta))
    thresholds = sorted({t for t in SENSITIVITY if t <= args.k} | {args.min_labelled, args.k})
    for key, name in EMBEDDINGS.items():
        X = embs[key]
        print(f"kNN on {name} ({X.shape[1]} dims)...", flush=True)
        nn = NearestNeighbors(n_neighbors=args.k + 1, algorithm="auto",
                              n_jobs=-1).fit(X)
        idx = nn.kneighbors(X, return_distance=False)[:, 1:]   # drop self
        for col, label, kind, fam, src in COVARIATES:
            if col not in cov:
                continue
            n_lev = n_levels_present(cov[col])
            m_lab = labelled_neighbours(idx, cov[col])
            for m_min in thresholds:
                e, n_scored = mean_knn_entropy(idx, cov[col], min_labelled=m_min)
                scored = (cov[col] >= 0) & (m_lab >= m_min)
                assert not n_scored or n_scored == int(scored.sum()), (col, m_min)
                rec = dict(embedding=name, covariate=col, label=label, family=fam,
                           kind=kind, source=src, n_levels=n_lev, min_labelled=m_min,
                           n_cells=len(sel), n_missing=n_missing[col], n_scored=n_scored,
                           mean_labelled_neighbours=(float(m_lab[scored].mean())
                                                     if n_scored else float("nan")),
                           entropy=e, **provenance)
                sens.append(rec)
                if m_min == args.min_labelled:
                    rows.append(rec)
            e = rows[-1]["entropy"]
            print(f"  {label:18s} {n_lev:4d} levels  missing {n_missing[col]:6,d}  "
                  f"scored {rows[-1]['n_scored']:7,d}  entropy {e:.3f}")

    df = pd.DataFrame(rows)
    df.to_parquet(args.out)
    pd.DataFrame(sens).to_parquet(args.sens_out)
    print(f"\n{Path(args.out).name} {df.shape}; {Path(args.sens_out).name} {len(sens)} rows")


if __name__ == "__main__":
    main()
