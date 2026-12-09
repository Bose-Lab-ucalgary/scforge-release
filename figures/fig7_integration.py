#!/usr/bin/env python
"""Figure 7 -- Integration: what was compared, and what shipped. 3 panels.

The atlas ships two integrated embeddings, Harmony and scVI. One strip shows both
on the same cells (with the unintegrated embedding); the two radars score them.

a  3 x 3 strip   unintegrated | Harmony | scVI, coloured by study (row 1),
                 by consensus compartment (row 2), by per-cell study-mixing
                 entropy (row 3)
b  radar         13 covariates scored by kNN mixing entropy; the two
                 biological covariates as 1 - entropy (separation), so every
                 spoke reads "further out is better"
c  radar         the seven scib metrics, batch = study (the scIB profile)

Colour convention: scVI = vermillion, Harmony = blue; studies keep their
Fig 3d / 6g colours (S.STUDY). Panels carry no prose.
Environment: HNSCOPE_RELEASE_DIR, HNSCOPE_INPUTS_DIR, HNSCOPE_CACHE_DIR, HNSCOPE_OUT_DIR (hnscope_style.py; README.md, section 'Figures'), HNSCOPE_DRAFT=1 (PNG only).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

C = S.cache_dir()
V = S.stats_dir()        # the Technical Validation statistics (scib_metrics.csv)
OUT = S.out_dir()
S.use_style()

SCVI, HARM = S.VERM, S.BLUE
_meta_path = S.META_DIR / "metadata.tsv"
# The release metadata table has these columns; stop on any other table instead of drawing from it.
_need = {"chemistry_kit", "hpv_status_flag"}
_have = set(pd.read_csv(_meta_path, sep="\t", nrows=0).columns)
assert _need <= _have, (
    f"{_meta_path} is not a release metadata table (missing {sorted(_need - _have)}); point "
    "HNSCOPE_RELEASE_DIR at the deposited release or HNSCOPE_METADATA_DIR at the metadata tables")
obs = pd.read_parquet(C / "obs.parquet", columns=["sample_id", "study", "compartment"])
# study is the one per-sample metadata field panel a reads from the atlas obs. It equals the
# metadata table's geo_series for every sample; asserted here.
_meta = pd.read_csv(_meta_path, sep="\t", dtype=str, keep_default_na=False,
                    usecols=["sample_id", "geo_series"]).set_index("sample_id")
_pairs = obs[["sample_id", "study"]].drop_duplicates().astype(str)
assert _pairs.sample_id.isin(_meta.index).all(), "atlas sample missing from metadata.tsv"
assert (_pairs.sample_id.map(_meta.geo_series) == _pairs.study).all(), \
    "atlas study differs from metadata.tsv geo_series"
print(f"  obs.study == metadata.tsv geo_series for all {len(_pairs)} atlas samples ({S.META_DIR})")
emb = pd.read_parquet(C / "embeddings.parquet")
pce = pd.read_parquet(C / "percell_entropy.parquet")
# Harmony's UMAP is ~2:1 tall; the other two are near square. Axis order is
# arbitrary in a UMAP, so Harmony is transposed to match (Fig 3 does the same).
emb["harm1"], emb["harm2"] = emb.harm2.copy(), emb.harm1.copy()
pce["harm1"], pce["harm2"] = pce.harm2.copy(), pce.harm1.copy()

study = obs.study.astype(str).values
STUDIES = list(pd.Series(study).value_counts().index)        # = S.STUDY order
sidx = pd.Series(study).map({s: i for i, s in enumerate(STUDIES)}).values
comp = obs.compartment.astype(str).str.replace("_", " ").values
ORDER = [c for c in S.COMPARTMENT_ORDER if c in set(comp)]
cidx = pd.Series(comp).map({c: i for i, c in enumerate(ORDER)}).fillna(len(ORDER)).astype(int).values
COMP_COLS = [S.COMPARTMENT.get(c, S.NEUTRAL) for c in ORDER] + [S.NEUTRAL]
rng = np.random.default_rng(0)

EMBS = [("unint", "unintegrated"), ("harm", "Harmony"), ("scvi", "scVI")]
# ONE cell set for every tile of rows 1-2: the cells that have coordinates in
# all three embeddings (the unintegrated UMAP was computed on a 200k subsample).
_fin = np.ones(len(emb), bool)
for k, _ in EMBS:
    _fin &= np.isfinite(emb[f"{k}1"].values) & np.isfinite(emb[f"{k}2"].values)
CELLS = np.where(_fin)[0]
print(f"  a: {len(CELLS):,} cells with all three embeddings")

# Each column is as wide as its embedding is wide-for-its-height, so no map is
# letterboxed. Rows are just tall enough for the square-ish maps to fill their
# (narrower) columns.
_asp = []
for k, _ in EMBS:
    x, y = emb[f"{k}1"].values[CELLS], emb[f"{k}2"].values[CELLS]
    _asp.append(float(np.ptp(x) / np.ptp(y)))
print("  a: column aspects", [round(a, 2) for a in _asp])
fig = plt.figure(figsize=(S.W2, 196 * S.MM))
gsA = GridSpec(3, 3, figure=fig, wspace=0.06, hspace=0.22, width_ratios=_asp,
               left=0.075, right=0.985, top=0.975, bottom=0.365)
gsB = GridSpec(1, 12, figure=fig, wspace=1.0,
               left=0.075, right=0.985, top=0.270, bottom=0.040)

X_L = 0.012


def letter_at(ax, letter, x_fig, dy=1.08):
    _p = ax.get_position()
    return S.panel_label(ax, letter, dx=(x_fig - _p.x0) / _p.width, dy=dy)


def tile(ax, x, y, colours, order=None, s=0.09):
    sh = rng.permutation(len(x)) if order is None else order
    ax.scatter(x[sh], y[sh], s=s, c=colours[sh] if not isinstance(colours, str) else colours,
               linewidths=0, rasterized=True)
    ax.set_xticks([]); ax.set_yticks([]); S.despine(ax, keep=())
    ax.set_aspect("equal"); ax.set_anchor("N")


# ================================================================ (a) strip ===
STUDY_COLS = np.array([S.STUDY[i] if i < 3 else S.INK_300 for i in range(len(STUDIES))])
axes = {}
for j, (key, name) in enumerate(EMBS):
    x, y = emb[f"{key}1"].values[CELLS], emb[f"{key}2"].values[CELLS]
    # row 1: study (top three in their Fig 3d colours, the other nine grey)
    ax = fig.add_subplot(gsA[0, j]); axes[(0, j)] = ax
    tile(ax, x, y, STUDY_COLS[sidx[CELLS]])
    ax.set_title(name, fontsize=6, color=S.INK, pad=3)
    if j == 0:
        letter_at(ax, "a", X_L, dy=1.12)
    else:
        ax.set_gid(f"panel-tile-{j}")
    # row 2: compartment
    ax = fig.add_subplot(gsA[1, j]); axes[(1, j)] = ax
    tile(ax, x, y, np.array(COMP_COLS)[cidx[CELLS]])
    ax.set_gid(f"panel-tile-{3 + j}")
    # row 3: per-cell study-mixing entropy (300k subsample, its own cache)
    ax = fig.add_subplot(gsA[2, j]); axes[(2, j)] = ax
    ax.set_gid(f"panel-tile-{6 + j}")
    if f"{key}_entropy" in pce.columns:
        ex, ey, ee = pce[f"{key}1"].values, pce[f"{key}2"].values, pce[f"{key}_entropy"].values
        ok = np.isfinite(ex) & np.isfinite(ey) & np.isfinite(ee)
        sh = rng.permutation(int(ok.sum()))
        sc = ax.scatter(ex[ok][sh], ey[ok][sh], c=ee[ok][sh], s=0.09, cmap=S.CMAP_MIX,
                        vmin=0, vmax=1, linewidths=0, rasterized=True)
        print(f"  a: {name} entropy median (drawn cells) {np.median(ee[ok]):.3f}")
    ax.set_xticks([]); ax.set_yticks([]); S.despine(ax, keep=()); ax.set_aspect("equal"); ax.set_anchor("N")
# row identity as y labels on the first column, not floating text
for i, lab in enumerate(("by study", "by compartment", "study-mixing entropy")):
    axes[(i, 0)].set_ylabel(lab, fontsize=5.2, color=S.INK, labelpad=4)
# keys, one per row, under the row
_p0 = axes[(0, 0)].get_position(); _p2 = axes[(0, 2)].get_position()
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.6, color=S.STUDY[i], label=STUDIES[i])
                    for i in range(3)]
                   + [Line2D([], [], marker="o", ls="", ms=2.6, color=S.INK_300,
                             label=f"other {len(STUDIES) - 3} studies")],
           loc="upper center", bbox_to_anchor=(0.5 * (_p0.x0 + _p2.x1), _p0.y0 + 0.006), ncol=4,
           fontsize=4.4, handletextpad=0.25, columnspacing=0.9, frameon=False)
_p1 = axes[(1, 0)].get_position()
fig.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.6, color=S.COMPARTMENT.get(c, S.NEUTRAL), label=c)
                    for c in ORDER],
           loc="upper center", bbox_to_anchor=(0.5 * (_p0.x0 + _p2.x1), _p1.y0 + 0.006), ncol=len(ORDER),
           fontsize=4.4, handletextpad=0.25, columnspacing=0.75, frameon=False)
_p3 = axes[(2, 0)].get_position()
cax = fig.add_axes([0.5 * (_p0.x0 + _p2.x1) - 0.10, _p3.y0 - 0.020, 0.20, 0.007])
cb = fig.colorbar(plt.cm.ScalarMappable(cmap=S.CMAP_MIX, norm=plt.Normalize(0, 1)), cax=cax,
                  orientation="horizontal")
cb.set_label("study-mixing entropy (1 = evenly mixed)", fontsize=4.6)
cb.set_ticks([0, 0.25, 0.5, 0.75, 1.0]); cb.set_ticklabels(["0", "0.25", "0.50", "0.75", "1"])
cb.ax.tick_params(labelsize=4.2, length=1.5); cb.outline.set_linewidth(0.4)

# ================================================= (b) covariate mixing, radar ==
# 13 covariates scored by kNN mixing entropy under each embedding, as two
# profiles on one radar. For a technical covariate high entropy is good (the
# batch is mixed away); for a biological one LOW entropy is good (cells still
# sit beside their own compartment). A radar cannot carry two directions, so
# the two biological covariates are drawn as 1 - entropy (separation) and
# every spoke reads "further out is better".
#
# The per-sample spokes (10x kit, HPV status, sex, donor, primary site, study) are scored from the
# metadata.tsv by compute_integration_qc.py, joined by sample_id, not from the atlas obs.
# HPV status and sex are unlabelled for some samples: a labelled cell is scored on its labelled
# neighbours only, and needs at least 15 of its 30 (10 or 20 instead of 15 moves no spoke by more
# than 0.004; cache/integration_qc_sensitivity.parquet).
qc = pd.read_parquet(C / "integration_qc.parquet")
# one row per embedding x spoke: pivot_table would silently average duplicates (e.g. a
# sensitivity table pasted in); the thresholds live in integration_qc_sensitivity.parquet
assert not qc.duplicated(["embedding", "label"]).any(), "integration_qc.parquet has duplicate spokes"
# ... and it must have been scored from the metadata covariates the figures read now
from compute_integration_qc import covariate_fingerprint, load_metadata
assert set(qc.meta_fingerprint) == {covariate_fingerprint(load_metadata())}, (
    f"integration_qc.parquet was built from different spoke covariates than {S.META_DIR}/metadata.tsv "
    "holds now; run compute_integration_qc.py again")
qcw = qc.pivot_table(index="label", columns="embedding", values="entropy")
TECH = ["sample", "donor", "% mitochondrial", "study", "% ribosomal", "UMIs / cell",
        "genes / cell", "sex", S.KIT_TERM, "HPV status", "primary site"]
BIO = ["cell compartment", "cell-cycle phase"]
# thirteen covariates: a spoke that was renamed or went missing from the cache
# would otherwise vanish from the radar through the membership filters below
assert set(qcw.index) == set(TECH) | set(BIO), sorted(set(qcw.index) ^ (set(TECH) | set(BIO)))
assert list(qcw.columns) == ["Harmony", "scVI"] and qcw.notna().all().all(), qcw.columns.tolist()
tech = sorted([it for it in TECH if it in qcw.index], key=lambda it: -qcw.loc[it, "Harmony"])
bio = [it for it in BIO if it in qcw.index]
rows = tech + bio
assert len(rows) == len(set(rows)) == 13, rows
labels_b = [it + "\n(mixing)" if it in tech else it + "\n(separation)" for it in rows]


def val_b(it, m):
    v = float(qcw.loc[it, m])
    return v if it in tech else 1.0 - v


def radar(ax, labels, series, rmax=1.0, label_fs=4.4, clear_rlabels=False):
    """series = [(name, values, colour, size)], closed polygons + dots."""
    n = len(labels)
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ang_c = np.concatenate([ang, ang[:1]])
    for name, vals, col, ms in series:
        v = np.concatenate([vals, vals[:1]])
        ax.plot(ang_c, v, color=col, lw=1.0, label=name, zorder=3)
        ax.fill(ang_c, v, color=col, alpha=0.12, zorder=2)
        ax.scatter(ang, vals, s=ms, color=col, zorder=4, edgecolors="white", linewidths=0.3)
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=label_fs)
    ax.tick_params(axis="x", pad=8)   # keeps the polar frame clear of the left-hand labels
    ax.set_ylim(0, rmax); ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=3.8, color=S.INK_SOFT)
    # radial tick labels: put them where their ACTUAL text boxes clear both polygon outlines,
    # every marker and the angular labels by the most. Candidate angles are scanned every
    # 3 degrees (not within 8 degrees of a spoke); each candidate is drawn (this axes only) so
    # the real window extents are used.
    ax.set_rlabel_position(90 + 180.0 / n)
    if clear_rlabels:
        fig = ax.figure; rend = fig.canvas.get_renderer(); kf = S.FONT_SCALE; px_mm = 25.4 / fig.dpi
        texts = list(ax.xaxis.get_ticklabels()) + list(ax.yaxis.get_ticklabels())
        saved = [(t, t.get_fontsize()) for t in texts]
        for t, fs in saved:
            t.set_fontsize(fs * kf)
        ax.draw(rend)
        segs, mk = [], []
        for _, vals, _, ms in series:
            P = ax.transData.transform(np.c_[np.r_[ang, ang[:1]], np.r_[vals, vals[:1]]])
            for p0, p1 in zip(P[:-1], P[1:]):
                segs.append(np.linspace(p0, p1, int(np.hypot(*(p1 - p0)) / 2) + 2))
            mk += [(p, np.sqrt(ms) / 2 * fig.dpi / 72 + 0.5 * fig.dpi / 72) for p in P[:-1]]
        samp = np.vstack(segs); line_hw = 0.5 * fig.dpi / 72          # half the 1 pt outline
        ang_boxes = [t.get_window_extent(rend) for t in ax.xaxis.get_ticklabels() if t.get_text()]
        spokes = np.degrees(ang) % 360
        best, best_deg = -1e9, 90 + 180.0 / n
        for deg in np.arange(0, 360, 3.0):
            if np.min(np.abs((deg - spokes + 180) % 360 - 180)) < 8:
                continue
            ax.set_rlabel_position(deg); ax.draw(rend)
            boxes = [t.get_window_extent(rend) for t in ax.yaxis.get_ticklabels() if t.get_text()]
            clr = 1e9
            for bb in boxes:
                dx = np.maximum(np.maximum(bb.x0 - samp[:, 0], samp[:, 0] - bb.x1), 0)
                dy = np.maximum(np.maximum(bb.y0 - samp[:, 1], samp[:, 1] - bb.y1), 0)
                clr = min(clr, np.min(np.hypot(dx, dy)) - line_hw)
                for (c, rr) in mk:
                    dx = max(bb.x0 - c[0], c[0] - bb.x1, 0); dy = max(bb.y0 - c[1], c[1] - bb.y1, 0)
                    clr = min(clr, np.hypot(dx, dy) - rr)
                for ab in ang_boxes:
                    dx = max(bb.x0 - ab.x1, ab.x0 - bb.x1, 0); dy = max(bb.y0 - ab.y1, ab.y0 - bb.y1, 0)
                    clr = min(clr, np.hypot(dx, dy))
            if clr > best:
                best, best_deg = clr, deg
        for t, fs in saved:
            t.set_fontsize(fs)
        ax.set_rlabel_position(best_deg)
        print(f"  radar: radial labels at {best_deg:.0f} deg, clearance {best * px_mm:.2f} mm")
    ax.grid(color=S.GRID, lw=0.3)
    ax.spines["polar"].set_color(S.GRID); ax.spines["polar"].set_linewidth(0.4)
    return ang


axb = fig.add_subplot(gsB[0, :7], projection="polar")
S.panel_label(axb, "b", dx=-0.36, dy=1.14)
radar(axb, labels_b, [("scVI", [val_b(it, "scVI") for it in rows], SCVI, 12),
                      ("Harmony", [val_b(it, "Harmony") for it in rows], HARM, 8)], label_fs=4.2,
      clear_rlabels=True)
axb.legend(loc="upper right", bbox_to_anchor=(1.32, 1.12), fontsize=4.6, handlelength=0.9,
           handletextpad=0.3, labelspacing=0.3, frameon=False)
print("  b:", {it: (round(qcw.loc[it, 'scVI'], 3), round(qcw.loc[it, 'Harmony'], 3)) for it in rows})

# =========================================== (c) the scIB profile, batch = study ===
# The seven scib metrics from the validation table Fig 3f uses (250k-cell
# subsample), batch = study for the batch-keyed ones. The sample-keyed iLISI in
# the same table is not drawn or quoted: samples are distinct donors whose
# cells should not interleave, so it does not measure batch correction.
sm = pd.read_csv(V / "scib_metrics.csv")
LAB = ["NMI", "ARI", "ASW_label", "cLISI"]
BAT = ["iLISI", "graph_connectivity", "silhouette_batch"]
sm = sm[(sm.metric.isin(LAB) & (sm.batch_key == "consensus_coarse"))
        | (sm.metric.isin(BAT) & (sm.batch_key == "study_accession"))]
piv = sm.pivot(index="metric", columns="embedding", values="value").reindex(LAB + BAT)
NICE = {"ASW_label": "ASW label", "graph_connectivity": "graph conn.", "silhouette_batch": "silhouette batch"}
axc = fig.add_subplot(gsB[0, 7:], projection="polar")
S.panel_label(axc, "c", dx=-0.36, dy=1.14)
radar(axc, [NICE.get(m, m) for m in piv.index],
      [("scVI", piv["X_scVI"].values, SCVI, 12), ("Harmony", piv["X_harmony"].values, HARM, 8)],
      label_fs=4.4, clear_rlabels=True)
axc.legend(loc="upper right", bbox_to_anchor=(1.28, 1.12), fontsize=4.6, handlelength=0.9,
           handletextpad=0.3, labelspacing=0.3, frameon=False)
print("  c:", piv.round(3).to_dict())

import page_fit
page_fit.fit_width(fig)     # saved page exactly 183 mm (Nature double column), centred on the ink
print("writing", S.save(fig, str(OUT / "Figure7_integration")))
