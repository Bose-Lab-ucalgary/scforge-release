#!/usr/bin/env python
"""Figure 6 -- Reuse: what a re-user gets in the released object on day one.

Panel letters follow the order the text cites them (reading order: left to
right, top to bottom). The code blocks below are not in letter order, because
later blocks reuse variables of earlier ones.

a  UMAP        the shipped level-2 immune subtypes (13) on the scVI UMAP
b  stacks      per-study composition of the T-cell and B-cell subtypes
c  board       immune level-2 subtypes: composition stack per compartment
d  dot plot    defining markers x level-2 subtypes (skipped if the cache is
               not built yet: extract_l2_markers.py)
e  sweep       Leiden resolution sweep (left) and the rank-size of the 88
               swept clusters (right): 12 canonical + 76 micro-clusters
f  UMAP        per-cell viral load (the layer host-only references discard)
g  violins     per-sample QC: genes, UMIs, mito %, doublet score, by study
h  dot matrix  coverage of the released per-cell fields, by study

No prose on panels.
Environment: HNSCOPE_RELEASE_DIR, HNSCOPE_INPUTS_DIR, HNSCOPE_CACHE_DIR, HNSCOPE_OUT_DIR (hnscope_style.py; README.md, section 'Figures'), HNSCOPE_DRAFT=1 (PNG only).
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mpl_scatter_density  # noqa: F401
from adjustText import adjust_text
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).parent))
import marsilea as ma
import marsilea.plotter as mp
import hnscope_style as S

C = S.cache_dir()
# per-cell viral UMIs (panel f): the validation statistics, the same directory Figs 4 and 5 read
V3S = S.stats_dir()
OUT = S.out_dir()
S.use_style()
S.enable_marsilea()

nice = lambda x: str(x).replace("_", " ")
# Per-SAMPLE metadata comes from the release metadata table (S.META_DIR/metadata.tsv) joined by
# sample_id (see Fig 3c).
# Study is the one other per-sample field read from the obs; it equals the table's geo_series for
# every sample, which the assert keeps true.
_meta_path = S.META_DIR / "metadata.tsv"
# These columns are read from the release metadata tables; stop if they are absent.
_need = {"chemistry_kit", "hpv_status_flag"}
_have = set(pd.read_csv(_meta_path, sep="\t", nrows=0).columns)
assert _need <= _have, (
    f"{_meta_path} is not a release metadata table (missing {sorted(_need - _have)}); point "
    "HNSCOPE_RELEASE_DIR at the deposited release or HNSCOPE_METADATA_DIR at the metadata tables")
_meta = pd.read_csv(_meta_path, sep="\t", dtype=str, keep_default_na=False,
                    usecols=["sample_id", "geo_series", "hpv_status"]).set_index("sample_id")
obs = pd.read_parquet(C / "obs.parquet")
obs["comp"] = obs.compartment.astype(str).str.replace("_", " ")
_ids = obs.sample_id.astype(str)
_pairs = pd.DataFrame({"sample_id": _ids, "study": obs.study.astype(str)}).drop_duplicates()
assert _pairs.sample_id.isin(_meta.index).all(), "atlas sample missing from metadata.tsv"
assert (_pairs.sample_id.map(_meta.geo_series) == _pairs.study).all(), \
    "atlas study differs from metadata.tsv geo_series"
obs["hpv_status"] = _ids.map(_meta.hpv_status).replace({"": "Unlabelled"}).values
print(f"  obs.study == metadata.tsv geo_series for all {len(_pairs)} atlas samples ({S.META_DIR})")
_emb = pd.read_parquet(C / "embeddings.parquet")
obs["umap1"], obs["umap2"] = _emb.scvi1.values, _emb.scvi2.values   # scVI, as Fig 3
STUDIES = list(obs.study.astype(str).value_counts().index)            # Fig 3d order
IMM = ["T cell", "NK", "B cell", "Myeloid", "Mast"]
L2_ORDER = ["CD4_T_cell", "CD8_T_cell", "Treg", "Exhausted_CD8", "NK_CD56dim",
            "B_cell", "Plasma_cell", "Monocyte", "Macrophage",
            "Inflammatory_Macrophage_SPP1", "cDC1", "pDC", "Mast_cell"]
L2_COMP = {"CD4_T_cell": "T cell", "CD8_T_cell": "T cell", "Treg": "T cell",
           "Exhausted_CD8": "T cell", "NK_CD56dim": "NK", "B_cell": "B cell",
           "Plasma_cell": "B cell", "Monocyte": "Myeloid", "Macrophage": "Myeloid",
           "Inflammatory_Macrophage_SPP1": "Myeloid", "cDC1": "Myeloid",
           "pDC": "Myeloid", "Mast_cell": "Mast"}
L2_NICE = {"Inflammatory_Macrophage_SPP1": "SPP1+ macrophage", "NK_CD56dim": "NK CD56dim",
           "Exhausted_CD8": "exhausted CD8", "CD4_T_cell": "CD4 T", "CD8_T_cell": "CD8 T",
           "B_cell": "B cell", "Plasma_cell": "plasma", "Mast_cell": "mast"}
l2nice = lambda s: L2_NICE.get(s, nice(s))
# subtype colour: the compartment hue, stepped by rank within the compartment
_rank = {}
for c in IMM:
    subs = [s for s in L2_ORDER if L2_COMP[s] == c]
    for j, s in enumerate(subs):
        _rank[s] = S.light(S.COMPARTMENT[c], 0.0 + 0.62 * j / max(len(subs) - 1, 1))
L2_COL = _rank

fig = plt.figure(figsize=(S.W2, 238 * S.MM))
# rows: a | b (UMAP + key, study stacks), c | d (subtype board, marker dot plot),
# e | f (resolution sweep, viral UMAP), g | h (QC violins, field coverage)
gs = GridSpec(4, 12, figure=fig, height_ratios=[1.20, 1.00, 1.10, 0.85],
              hspace=0.30, wspace=1.0,
              left=0.070, right=0.995, top=0.968, bottom=0.045)


def letter_at(ax, letter, x_fig, dy=1.08):
    _p = ax.get_position()
    return S.panel_label(ax, letter, dx=(x_fig - _p.x0) / _p.width, dy=dy)


def umap_axes(ax):
    ax.set_xticks([]); ax.set_yticks([]); S.despine(ax, keep=()); ax.set_aspect("equal")


X_L = 0.012      # figure-x of every left-column letter

# --- density calibration -------------------------------------------------------
# The UMAP layers are tuned on a reference layout (183 x 228 mm, two UMAPs in the
# top row). Opacity = cells per rendered bin, so the bin (scatter_density dpi) or the
# marker (plain scatter s) is scaled with the panel size to keep the colour intensity.
# The reference geometry, written out as its gridspec:
_REF = dict(W=183.0, H=228.0, left=0.070, right=0.975, top=0.968, bottom=0.045,
            ratios=(1.05, 0.95, 1.05, 0.85), hspace=0.28, wspace=1.0, ncol=12)


def _ref_cell_mm(row, ncols_spanned):
    """(width, height) in mm of a gridspec cell of the original layout."""
    o = _REF
    n = len(o["ratios"])
    cw = (o["right"] - o["left"]) * o["W"] / (o["ncol"] + (o["ncol"] - 1) * o["wspace"])
    ch = (o["top"] - o["bottom"]) * o["H"] / (n + (n - 1) * o["hspace"])
    return (ncols_spanned * cw + (ncols_spanned - 1) * o["wspace"] * cw,
            ch * n * o["ratios"][row] / sum(o["ratios"]))


def _eq_w(box_wh, xr, yr):
    """Width (mm) of an equal-aspect axes that fits box (w, h) for data ranges xr, yr."""
    return min(box_wh[0], box_wh[1] * xr / yr)


def _drawn_w_mm(ax):
    return ax.get_position().width * fig.get_figwidth() * 25.4

# ==================================================== (a) level-2 subtypes ==
# Fig 3a shows the compartments on this embedding. This panel shows the level-2
# subtype field: 13 immune
# subtypes, in the lightness-stepped compartment hues c, b and d use. A cell
# without a subtype falls back to its level-1 compartment in the Fig 3a hue;
# every immune cell carries a subtype, so the fallback is only the non-immune
# compartments and their hues never collide with a subtype's.
axa = fig.add_subplot(gs[0, :6], projection="scatter_density")
_okm = obs.umap1.notna().values
_xr_a = float(np.nanmax(obs.umap1.values[_okm]) - np.nanmin(obs.umap1.values[_okm])) + 1.0   # +-0.5 limits below
_yr_a = float(np.nanmax(obs.umap2.values[_okm]) - np.nanmin(obs.umap2.values[_okm])) + 1.0
axa.set_xlim(np.nanmin(obs.umap1.values[_okm]) - 0.5, np.nanmax(obs.umap1.values[_okm]) + 0.5)
axa.set_ylim(np.nanmin(obs.umap2.values[_okm]) - 0.5, np.nanmax(obs.umap2.values[_okm]) + 0.5)
axa.set_aspect("equal"); axa.apply_aspect()
# bins per panel width held at the reference layout's: dpi = 600 * w_ref / w_panel
W_A_REF = _eq_w(_ref_cell_mm(0, 6), _xr_a, _yr_a)
W_A_PANEL = _drawn_w_mm(axa)
DPI_A = 600 * W_A_REF / W_A_PANEL
print(f"  a: panel {W_A_PANEL:.1f} mm (reference {W_A_REF:.1f}) -> density dpi {DPI_A:.0f} (reference 600)")
cl = obs.cluster_relabeled.astype(str)
l2all = obs.l2_subtype.astype(str)
ok = obs.umap1.notna().values
_has_l2 = l2all.isin(L2_ORDER)
L1_FALLBACK = [c for c in S.COMPARTMENT_ORDER if c not in IMM
               and ((obs.comp == c) & ~_has_l2).any()]
lab_a = l2all.where(_has_l2, obs.comp)
COL_A = {**L2_COL, **{c: S.COMPARTMENT[c] for c in L1_FALLBACK}}
for sname in sorted(L2_ORDER + L1_FALLBACK, key=lambda k: -(lab_a == k).sum()):
    m = (lab_a == sname).values & ok
    if m.sum() < 200:
        continue
    axa.scatter_density(obs.umap1.values[m], obs.umap2.values[m], color=COL_A[sname],
                        vmin=0, vmax=4, dpi=DPI_A, zorder=2 if sname in L2_COL else 1)
# scatter_density does not autoscale, so the window is set explicitly
_xa = obs.umap1.values[ok]; _ya = obs.umap2.values[ok]
axa.set_xlim(np.nanmin(_xa) - 0.5, np.nanmax(_xa) + 0.5)
axa.set_ylim(np.nanmin(_ya) - 0.5, np.nanmax(_ya) + 0.5)
umap_axes(axa)
axa.apply_aspect()      # the equal-aspect box is narrower than its cell: letter off the final box
letter_at(axa, "a", X_L)
axa.legend(handles=[Line2D([], [], marker="o", ls="", ms=2.8, color=L2_COL[k],
                           label=f"{l2nice(k)} ({int((l2all == k).sum()) // 1000}k)")
                    for k in L2_ORDER]
                   + [Line2D([], [], marker="o", ls="", ms=2.8, color=COL_A[c],
                             label=f"{c} ({int((lab_a == c).sum()) // 1000}k)")
                      for c in L1_FALLBACK],
           loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=6, fontsize=4.0,
           handletextpad=0.25, columnspacing=0.8, labelspacing=0.3, frameon=False)
N_ALL = int(ok.sum())
print("  a: subtypes", {k: int((l2all == k).sum()) for k in L2_ORDER})

# ============================================================ (f) viral UMAP ====
# Same orientation as Fig 3a.
# Per-cell viral UMIs from the atlas counts layer (the conservative,
# Cell Ranger system); colour = log10(UMI + 1), capped at the 99th percentile
# of the non-zero cells; infected cells drawn last so they are not buried.
axb = fig.add_subplot(gs[2, 7:])
axb.set_anchor("W")     # keep the equal-aspect map against its letter, not centred in a wide cell
hv = pd.read_parquet(V3S / "hpv_percell_obs.parquet")
# the per-cell table is joined by position, so it must be the atlas cells in the atlas order
assert len(hv) == len(obs) and (hv.sample_id.astype(str).values == obs.sample_id.astype(str).values).all(), \
    f"{V3S}/hpv_percell_obs.parquet is not row-aligned with cache/obs.parquet"
o2 = obs.reset_index(drop=True).copy()
o2["viral"] = hv.hpv_umi_percell.values
o2 = o2[o2.umap1.notna()]
vv = np.log10(o2.viral.values + 1)
VMAX = float(np.percentile(vv[vv > 0], 99))
od = np.argsort(vv)
# explicit limits = what autoscale (5 % margins) would give, so the drawn width is known
# before the markers are sized
_x1, _x2 = float(o2.umap1.min()), float(o2.umap1.max())
_y1, _y2 = float(o2.umap2.min()), float(o2.umap2.max())
axb.set_xlim(_x1 - 0.05 * (_x2 - _x1), _x2 + 0.05 * (_x2 - _x1))
axb.set_ylim(_y1 - 0.05 * (_y2 - _y1), _y2 + 0.05 * (_y2 - _y1))
axb.set_aspect("equal"); axb.apply_aspect()
# marker area scales with panel AREA so coverage (cells x marker area / panel area) is
# the reference layout's: s = 0.05 * (w_panel / w_ref)^2
W_F_REF = _eq_w(_ref_cell_mm(0, 6), 1.1 * (_x2 - _x1), 1.1 * (_y2 - _y1))
W_F_PANEL = _drawn_w_mm(axb)
S_F = 0.05 * (W_F_PANEL / W_F_REF) ** 2
print(f"  f: panel {W_F_PANEL:.1f} mm (reference {W_F_REF:.1f}) -> marker s {S_F:.3f} (reference 0.05)")
axb.scatter(o2.umap1.values[od], o2.umap2.values[od], s=S_F, c=vv[od],
            cmap=S.CMAP_VIRAL, vmin=0, vmax=VMAX, linewidths=0, rasterized=True)
umap_axes(axb)
axb.apply_aspect()
letter_at(axb, "f", axb.get_position().x0 - 0.008)
cbb = fig.colorbar(plt.cm.ScalarMappable(cmap=S.CMAP_VIRAL, norm=plt.Normalize(0, VMAX)),
                   cax=axb.inset_axes([1.02, 0.15, 0.03, 0.70]))
cbb.set_label("log₁₀(viral UMIs + 1)", fontsize=4.6)
cbb.ax.tick_params(labelsize=4.2, length=1.5); cbb.outline.set_linewidth(0.4)
print(f"  f: vmax {VMAX:.3f}, cells>0 {(vv > 0).sum():,}")

# ============================================ (e) resolution sweep + rank-size ==
gsc = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, :7], width_ratios=[0.8, 1.0], wspace=0.45)
axc1 = fig.add_subplot(gsc[0, 0]); axc2 = fig.add_subplot(gsc[0, 1])
letter_at(axc1, "e", X_L)
mem = pd.read_csv(S.stage_dir("07_cluster") / "stats/cluster_membership.csv")
sil = pd.read_csv(S.stage_dir("07_cluster") / "stats/cluster_silhouette_per_resolution.csv")
sil.columns = ["resolution", "mean_silhouette"]
ncl = {float(c.split("leiden_")[1].replace("_", ".")): mem[c].nunique()
       for c in mem.columns if c.startswith("leiden_") and c != "leiden_selected"}
sil["n_clusters"] = sil.resolution.map(ncl)
axc1.plot(sil.resolution, sil.mean_silhouette, "-o", color=S.DIAG, ms=3.5, lw=1.0, zorder=3)
best = sil.loc[sil.mean_silhouette.idxmax()]
axc1.scatter([best.resolution], [best.mean_silhouette], s=46, facecolor="none",
             edgecolor=S.INK, lw=0.9, zorder=5)
_sv = sil.mean_silhouette.values
for _i, (_, r) in enumerate(sil.iterrows()):
    # the label goes where no line passes: above the dot, up and right where the line arrives from
    # higher up, below the dot at a local minimum (both neighbours higher)
    _hi_l = _i > 0 and _sv[_i - 1] > _sv[_i]
    _hi_r = _i < len(_sv) - 1 and _sv[_i + 1] > _sv[_i]
    if _hi_l and _hi_r:
        _off, _ha, _va = (0, -5), "center", "top"
    elif _hi_l:
        _off, _ha, _va = (3.5, 3.5), "left", "baseline"
    else:
        _off, _ha, _va = (0, 5), "center", "baseline"
    axc1.annotate(f"{int(r.n_clusters)}", xy=(r.resolution, r.mean_silhouette),
                  xytext=_off, textcoords="offset points", ha=_ha, va=_va,
                  fontsize=4.2, color=S.INK_SOFT)
axc1.set_xlabel("Leiden resolution"); axc1.set_ylabel("mean silhouette")
axc1.set_ylim(sil.mean_silhouette.min() - 0.01, sil.mean_silhouette.max() + 0.02)
axc1.grid(); axc1.set_axisbelow(True); S.despine(axc1)
print("  e: sweep", dict(zip(sil.resolution, zip(sil.n_clusters, sil.mean_silhouette.round(3)))))

sel = mem.leiden_selected.values
M = pd.crosstab(sel, cl.values)
size = M.sum(axis=1).sort_values(ascending=False)
dominant = M.div(M.sum(axis=1), axis=0).idxmax(axis=1).reindex(size.index)
mapped = (dominant != "NA").values
rank = np.arange(1, len(size) + 1)
axc2.scatter(rank[mapped], size.values[mapped], s=11, color=S.DIAG, zorder=3,
             label=f"canonical ({mapped.sum()})")
axc2.scatter(rank[~mapped], size.values[~mapped], s=9, color=S.INK_400, zorder=3,
             label=f"micro-cluster ({(~mapped).sum()})")
axc2.set_yscale("log"); axc2.set_xlabel("swept cluster, rank by size"); axc2.set_ylabel("cells")
axc2.grid(); axc2.set_axisbelow(True); S.despine(axc2)
axc2.legend(loc="upper right", handletextpad=0.2, fontsize=4.4, labelspacing=0.3, borderpad=0.3)
big = size.values[mapped].sum(); small = size.values[~mapped].sum()
print(f"  e: {mapped.sum()} canonical hold {big / (big + small):.4f}; micro median {np.median(size.values[~mapped]):.0f}")

# ======================================== (c) immune level-2 subtypes, a board ==
# Compartment spine (T cell, NK, B cell, Myeloid, Mast) with the subtype stack
# (fraction of the compartment). Composition only: the panel carries no
# validation verdict. v1_immune_subtypes.py assigns each scVI sub-cluster the
# subtype with the highest mean marker score; its gate then tests the defining
# marker, one of those same genes, by one-vs-rest AUROC (a descriptive measure of
# how cleanly the assignment separates; undefined for a compartment with one subtype).
l2 = obs[obs.l2_subtype.astype(str) != "NA"].copy(); l2["l2"] = l2.l2_subtype.astype(str)
ct = pd.crosstab(l2.comp, l2.l2).reindex(index=IMM, columns=L2_ORDER).fillna(0)
frac = ct.div(ct.sum(1), axis=0) * 100
# the board must fit INSIDE its cell: Marsilea renders at its own size
_cd = gs[1, :5].get_position(fig)
RECT_D = (X_L - 0.002, _cd.y0, _cd.x1 + 0.005, _cd.y1)
subd = S.marsilea_cell(fig, RECT_D, "c", dx=0.002, dy=1.08)
# fills the cell: legend to the RIGHT (two columns), no cell-count bar; the stack is
# sized (1.40 in) so that stack plus legend fit the cell.
hd = ma.WhiteBoard(width=0.05, height=1.80, init_main=False)
hd.add_left(mp.Labels(IMM, fontsize=4.8), pad=.02)
hd.add_right(mp.StackBar(frac.T.values, items=[l2nice(s) for s in L2_ORDER],
                         colors=[L2_COL[s] for s in L2_ORDER], width=0.72,
                         label="% of compartment", label_props=dict(fontsize=4.6),
                         edgecolor="white", linewidth=0.3,
                         legend_kws=dict(title="level-2 subtype", fontsize=4.0, size=0.42, ncol=2)),
             size=1.40, pad=.10)
hd.add_legends(side="right", pad=.08)
S.render_in(hd, subd, base=4.6)
for _t in subd.texts:   # S.tame() clamps every text to 5.4 pt, letter included
    if _t.get_gid() == "panel-letter":
        _t.set_fontsize(8)
print("  c: composition only", frac.round(1).to_dict("index"))

# ================================= (b) T-cell and B-cell subtypes, study by study ==
# What a re-user needs before pooling is the COMPOSITION, per study, of the two
# compartments whose subtypes separate most cleanly by marker: T cell
# (CD4 / CD8 / Treg / exhausted CD8) and B cell (B / plasma).
# a spacer column to the left of the stacks holds the study tick labels, so the
# letter sits at the cell edge
gsb = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 6:], width_ratios=[0.20, 1.0], wspace=0.0)
X_B = fig.add_subplot(gsb[0, 0]).get_position().x0; fig.delaxes(fig.axes[-1])
gse = GridSpecFromSubplotSpec(1, 2, subplot_spec=gsb[0, 1], width_ratios=[1.0, 1.0], wspace=0.30)
axe1 = fig.add_subplot(gse[0, 0]); axe2 = fig.add_subplot(gse[0, 1], sharey=axe1)
letter_at(axe1, "b", X_B)
for ax, comp in ((axe1, "T cell"), (axe2, "B cell")):
    subs = [s_ for s_ in L2_ORDER if L2_COMP[s_] == comp]
    sub = l2[l2.comp == comp]
    ct_ = pd.crosstab(sub.study.astype(str), sub.l2).reindex(index=STUDIES, columns=subs).fillna(0)
    fr_ = ct_.div(ct_.sum(1), axis=0) * 100
    left = np.zeros(len(STUDIES))
    for s_ in subs:
        ax.barh(np.arange(len(STUDIES))[::-1], fr_[s_].values, left=left, height=0.72,
                color=L2_COL[s_], edgecolor="white", linewidth=0.3, label=l2nice(s_))
        left += fr_[s_].values
    ax.set_xlim(0, 100); ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel(f"% of {comp}s")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.10), ncol=len(subs) if len(subs) < 3 else 2,
              fontsize=4.0, handlelength=0.9, handletextpad=0.3, columnspacing=0.8,
              labelspacing=0.25, frameon=False)
    ax.grid(axis="x"); ax.set_axisbelow(True); S.despine(ax)
axe1.set_yticks(np.arange(len(STUDIES))[::-1]); axe1.set_yticklabels(STUDIES, fontsize=4.2)
axe2.tick_params(axis="y", labelleft=False, length=0)
# the right-hand '100' tick label overhangs the page, so both stacks are narrowed
# by 1.2 mm in total (left edge fixed) so the saved page is exactly 183 mm
fig.canvas.draw()
_p1, _p2 = axe1.get_position(), axe2.get_position()
_s = 1 - (1.2 / 25.4) / ((_p2.x1 - _p1.x0) * fig.get_figwidth())
for _a, _p in ((axe1, _p1), (axe2, _p2)):
    _a.set_position([_p1.x0 + (_p.x0 - _p1.x0) * _s, _p.y0, _p.width * _s, _p.height])

# ================================================ (d) level-2 marker dot plot ==
# Plain matplotlib, not a Marsilea board: the dot plot needs to be as large as
# the panels beside it. Rows = subtypes grouped by compartment (c's order),
# with the compartment colour band on the left as in Fig 3e; columns = the
# defining marker of each subtype plus canonical companions; dot area = % of
# cells expressing, colour = mean log1p raw counts.
if (C / "l2_markers.parquet").exists():
    mk = pd.read_parquet(C / "l2_markers.parquet")
    genes = list(dict.fromkeys(mk.gene))
    subs = [s_ for s_ in L2_ORDER if s_ in set(mk.l2_subtype)]
    _pct = mk.pivot(index="l2_subtype", columns="gene", values="pct").reindex(index=subs, columns=genes).fillna(0).values
    _expr = mk.pivot(index="l2_subtype", columns="gene", values="mean_expr").reindex(index=subs, columns=genes).fillna(0).values
    # band | (room for the row labels) | matrix, as in Fig 3e
    # (a third, empty column keeps the size key and colourbar inside the cell)
    gsf = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 5:], width_ratios=[0.30, 1.0, 0.18], wspace=0.0)
    axf = fig.add_subplot(gsf[0, 1])
    X_F = fig.add_subplot(gsf[0, 0]).get_position().x0; fig.delaxes(fig.axes[-1])
    letter_at(axf, "d", X_F)
    yy = np.arange(len(subs))[::-1]
    _pos = axf.get_position()
    _pitch_pt = min(_pos.height * fig.get_figheight() * 72 / len(subs),
                    _pos.width * fig.get_figwidth() * 72 / len(genes))
    _DMAX = 0.85 * _pitch_pt
    X_, Y_ = np.meshgrid(np.arange(len(genes)), yy)
    axf.scatter(X_.ravel(), Y_.ravel(), s=(np.sqrt(_pct.ravel() / 100.0) * _DMAX) ** 2 + 1.0,
                c=_expr.ravel(), cmap=S.CMAP_EXPR, vmin=0, vmax=float(_expr.max()),
                edgecolors="white", linewidths=0.25, zorder=3)
    # compartment groups: a rule between groups and the row labels in the
    # compartment's colour (a side band read as an abundance bar)
    _grp = [L2_COMP[s_] for s_ in subs]
    for i in range(1, len(subs)):
        if _grp[i] != _grp[i - 1]:
            axf.axhline(yy[i - 1] - 0.5, color=S.RULE, lw=0.5, zorder=2)
    axf.set_xlim(-0.6, len(genes) - 0.4); axf.set_ylim(-0.6, len(subs) - 0.4)
    axf.set_xticks(range(len(genes))); axf.set_xticklabels(genes, rotation=90, fontsize=4.4)
    axf.set_yticks(yy); axf.set_yticklabels([l2nice(s_) for s_ in subs], fontsize=4.6)
    for _t, s_ in zip(axf.get_yticklabels(), subs):
        _t.set_color(S.COMPARTMENT[L2_COMP[s_]]); _t.set_fontweight("bold")
    axf.tick_params(length=0)
    S.despine(axf, keep=())
    for sp in axf.spines.values():
        sp.set_visible(True); sp.set_linewidth(S.STROKE_AXIS); sp.set_color(S.RULE)
    _hk = [Line2D([], [], marker="o", ls="", color=S.INK_400, mec="white", mew=0.25,
                  ms=np.sqrt((np.sqrt(f_) * _DMAX) ** 2 + 1.0), label=f"{int(f_ * 100)}%")
           for f_ in (0.25, 0.5, 0.75, 1.0)]
    axf.legend(handles=_hk, loc="upper left", bbox_to_anchor=(1.01, 1.0), title="% cells",
               title_fontsize=4.4, fontsize=4.2, labelspacing=0.9, handletextpad=0.6,
               borderpad=0.2, frameon=False)
    cbf = fig.colorbar(plt.cm.ScalarMappable(cmap=S.CMAP_EXPR, norm=plt.Normalize(0, float(_expr.max()))),
                       cax=axf.inset_axes([1.05, 0.05, 0.03, 0.38]))
    cbf.set_label("mean log1p expr", fontsize=4.4)
    cbf.ax.tick_params(labelsize=4.0, length=1.5); cbf.outline.set_linewidth(0.4)
else:
    print("  d: cache/l2_markers.parquet missing -- panel skipped (run extract_l2_markers.py)")

# ========================================================== (g) QC violins ==
# Per-sample medians of four per-cell QC fields: a violin per study over its
# samples, with every sample as a dot on top and the study median as a tick.
qc = pd.read_parquet(C / "qc_obs.parquet")
qc["study"] = obs.study.astype(str).values
qs = (qc.groupby(["study", "sample_id"], observed=True)
        .agg(genes=("n_genes_by_counts", "median"), umis=("total_counts", "median"),
             mito=("pct_counts_mt", "median"), dbl=("scrublet_score", "median"),
             n=("n_genes_by_counts", "size")).reset_index())
qs = qs[qs.n > 0]
# Four violin panels, 12 rotated study IDs each. The y-axis labels sit on top of each
# axis as horizontal titles, and the width goes to the axes: gaps are sized per panel to
# its own tick labels (8.5 / 5.0 / 9.0 mm of the 96 mm region), so each axis is ~18.4 mm
# wide, pitch ~1.5 mm.
_GAPS_MM = (8.5, 5.0, 9.0)
_w_mm = (96.0 - sum(_GAPS_MM)) / 4
gsg = GridSpecFromSubplotSpec(1, 7, subplot_spec=gs[3, :7], wspace=0.0,
                              width_ratios=[1, _GAPS_MM[0] / _w_mm, 1, _GAPS_MM[1] / _w_mm,
                                            1, _GAPS_MM[2] / _w_mm, 1])
_rng = np.random.default_rng(2)
for k, (col, lab, logy) in enumerate((("genes", "median genes / cell", True),
                                       ("umis", "median UMIs / cell", True),
                                       ("mito", "median mito %", False),
                                       ("dbl", "median doublet score", False))):
    ax = fig.add_subplot(gsg[0, 2 * k])
    if k == 0:
        letter_at(ax, "g", X_L)
    data = [qs.loc[qs.study == s_, col].values for s_ in STUDIES]
    vdata = [np.log10(v) if logy else v for v in data]
    _idx = [i for i, v in enumerate(vdata) if len(v) > 1]
    parts = ax.violinplot([vdata[i] for i in _idx], positions=_idx, widths=0.85,
                          showextrema=False, showmedians=False)
    for body, i in zip(parts["bodies"], _idx):
        body.set_facecolor(S.STUDY[i]); body.set_edgecolor("none"); body.set_alpha(0.30)
    for i, v in enumerate(vdata):
        ax.scatter(i + _rng.uniform(-0.18, 0.18, len(v)), v, s=3.5, color=S.STUDY[i],
                   linewidths=0, zorder=3, alpha=0.95)
        ax.hlines(np.median(v), i - 0.30, i + 0.30, color=S.INK, lw=0.8, zorder=4)
    if logy:
        lo = min(np.min(v) for v in vdata) - 0.1; hi = max(np.max(v) for v in vdata) + 0.1
        _tk = [np.log10(t) for t in (300, 1000, 3000, 10000, 30000) if lo < np.log10(t) < hi]
        ax.set_yticks(_tk); ax.set_yticklabels([f"{10 ** t:,.0f}" for t in _tk])
    ax.set_xticks(range(len(STUDIES))); ax.set_xticklabels(STUDIES, rotation=90, fontsize=3.8)
    ax.set_xlim(-0.55, len(STUDIES) - 0.45)
    ax.set_title(lab, fontsize=4.6, loc="left", pad=2.0, color=S.INK); ax.tick_params(axis="y", labelsize=4.2)
    ax.grid(axis="y"); ax.set_axisbelow(True); S.despine(ax)

# ================================================ (h) coverage of the fields ==
# For each released per-cell field, the % of each study's cells carrying a
# value, as a dot whose AREA is that % -- presence/absence reads at a glance
# and the partial field (level-2 subtype) shows as small dots with the number
# printed. Prevalence rows (viral UMIs > 0, infected) are biology, not
# coverage, and are not here (Fig 4, 5e). The malignant call is not a row: it
# exists only for the 12 Numbat samples, so its per-study coverage reflects which
# samples were run, not the field.
_gsh = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[3, 7:], width_ratios=[0.42, 1.0], wspace=0.0)
axh = fig.add_subplot(_gsh[0, 1])
X_H = fig.add_subplot(_gsh[0, 0]).get_position().x0; fig.delaxes(fig.axes[-1])
letter_at(axh, "h", X_H)
FIELDS = [("compartment", (obs.comp != "Unresolved").values),
          ("high-confidence label", (obs.confidence.astype(str) == "high").values),
          ("level-2 subtype", l2all.isin(L2_ORDER).values),
          ("HPV status (sample)", obs.hpv_status.astype(str).isin(["Positive", "Negative"]).values),
          ("canonical cluster", (cl != "NA").values)]
stu = obs.study.astype(str).values
cov = np.array([[float(np.mean(m[stu == s_])) * 100 for s_ in STUDIES] for _, m in FIELDS])
# rows by mean coverage (complete fields on top), studies by mean coverage
# (complete studies on the left): the partial field and the studies that
# lack a label then form one block at the bottom-right
_ro = np.argsort(-cov.mean(axis=1), kind="stable"); _co = np.argsort(-cov.mean(axis=0), kind="stable")
FIELDS = [FIELDS[i] for i in _ro]; H_STUDIES = [STUDIES[j] for j in _co]
cov = cov[np.ix_(_ro, _co)]
_ph = axh.get_position()
_pitch = min(_ph.height * fig.get_figheight() * 72 / len(FIELDS),
             _ph.width * fig.get_figwidth() * 72 / len(STUDIES))
_DM = 0.86 * _pitch
Xh, Yh = np.meshgrid(np.arange(len(H_STUDIES)), np.arange(len(FIELDS))[::-1])
axh.scatter(Xh.ravel(), Yh.ravel(), s=(np.sqrt(cov.ravel() / 100.0) * _DM) ** 2 + 0.5,
            c=cov.ravel(), cmap=S.CMAP_META, vmin=0, vmax=100, edgecolors="white",
            linewidths=0.3, zorder=3)
for i in range(cov.shape[0]):
    for j in range(cov.shape[1]):
        v = cov[i, j]
        if 0 < v < 99.5:
            axh.text(j, Yh[i, j] - 0.36, f"{v:.0f}", ha="center", va="top", fontsize=3.4, color=S.INK)
        elif v == 0:
            axh.text(j, Yh[i, j], "–", ha="center", va="center", fontsize=4.5, color=S.INK_400)
axh.set_xlim(-0.6, len(H_STUDIES) - 0.4); axh.set_ylim(-0.7, len(FIELDS) - 0.4)
axh.set_xticks(range(len(H_STUDIES))); axh.set_xticklabels(H_STUDIES, rotation=90, fontsize=3.8)
axh.set_yticks(np.arange(len(FIELDS))[::-1]); axh.set_yticklabels([f for f, _ in FIELDS], fontsize=4.2)
axh.tick_params(length=0); S.despine(axh, keep=())
axh.grid(True, lw=0.3); axh.set_axisbelow(True)
axh.set_xlabel("dot area = % of cells with a value", fontsize=4.4)

import page_fit
page_fit.fit_width(fig)     # saved page exactly 183 mm (Nature double column), centred on the ink
print("writing", S.save(fig, str(OUT / "Figure6_reuse")))
