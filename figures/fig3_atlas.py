#!/usr/bin/env python
"""Figure 3 -- The integrated atlas. 7 panels, Nature double column.

Panel letters follow the order the text cites them (a..g, left to right, top to
bottom):

a  UMAP          1.55M cells by consensus compartment (scVI), directly labelled
b  cross-layout  ONE compartment spine: cells, study mix, confidence tier and
                 two-voter agreement
c  matrix        CellTypist x marker confusion, log cells, diagonal ringed,
                 rows and columns in g's lineage order
d  calibration   two-voter agreement vs marker score; dot area = cells per bin
e  entropy map   per-CELL kNN Shannon entropy of study composition = batch mixing
f  UMAP          HPV status
g  dot plot      canonical markers x compartments, rows banded by lineage

Grid: row 1 a | b, row 2 c | d | e, row 3 f | g.

The scIB comparison is Figure 7c. Panels carry no prose.
Environment: HNSCOPE_RELEASE_DIR, HNSCOPE_INPUTS_DIR, HNSCOPE_CACHE_DIR, HNSCOPE_OUT_DIR (hnscope_style.py; README.md, section 'Figures'), HNSCOPE_DRAFT=1 (PNG only).
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mpl_scatter_density  # noqa: F401  (registers the projection)
from adjustText import adjust_text
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).parent))
import marsilea as ma
import marsilea.plotter as mp

import hnscope_style as S

C = S.cache_dir()
OUT = S.out_dir()
S.use_style()
S.enable_marsilea()

# Per-SAMPLE metadata comes from the release metadata table (S.META_DIR/metadata.tsv) joined by
# sample_id. Study is the one other per-sample field read from the obs; it equals the table's
# geo_series for every sample, which the assert keeps true.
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
print("  3f cells by author-reported HPV status:",
      {k: int((obs.hpv_status == k).sum()) for k in ("Positive", "Negative", "Unlabelled")})
# The UMAP and the neighbour statistics use the scVI embedding (obsm X_umap_scVI);
# its UMAP is 24.6 x 22.6, near square, and is used as-is. Figure 7 shows the
# comparison with Harmony.
#
# The compartment labels drawn here are embedding-INDEPENDENT: CellTypist runs
# its own over-clustering and marker scoring is expression-based, so neither
# inherits the integration choice. The Leiden partition does (Figure 6d,e), and
# is labelled as Harmony-derived there.
_emb = pd.read_parquet(C / "embeddings.parquet")
obs["umap1"], obs["umap2"] = _emb.scvi1.values, _emb.scvi2.values
# canonical study order = rank in the UNFILTERED atlas cell count (the same
# ranking Figs 1c, 6g and 7 use), taken BEFORE the NaN-UMAP filter, so the S.STUDY
# colours are the same in every figure
STUDY_RANK = list(obs.study.astype(str).value_counts().index)
obs = obs[obs.umap1.notna() & obs.umap2.notna()]
N = len(obs)
print(f"{N:,} cells with UMAP coordinates")

ORDER = [c for c in S.COMPARTMENT_ORDER if c in set(obs.comp)]
_FS, _FSS = 4.6, 4.0

# ---------------------------------------------------------------- LAYOUT ----
# Seven panels in three bands, laid out in MILLIMETRES (Nature double column =
# 183 mm wide) and converted to figure fractions once. Letters read a..g in the
# order the text cites them:
#
#   row 1   a UMAP compartment (square-ish)  |  b compartment cross-layout
#   row 2   c voter confusion | d calibration | e mixing-entropy UMAP
#   row 3   f UMAP HPV status                |  g marker dot plot
#
# b and g are Marsilea boards and take RECTANGLES, not GridSpec cells:
# add_subfigure() ignores a grid's margins (see S.subfig_at). Everything else
# is a plain axes box. y is measured from the TOP of the figure.
FW, FH = 183.0, 222.0
fig = plt.figure(figsize=(S.W2, FH * S.MM))


def _box(x0, y0, x1, y1):
    """mm box (x0, y0 top)-(x1, y1 bottom) -> [left, bottom, width, height]."""
    return [x0 / FW, 1 - y1 / FH, (x1 - x0) / FW, (y1 - y0) / FH]


def _rect(x0, y0, x1, y1):
    """mm box -> (left, bottom, right, top) figure fractions (RECT_* style)."""
    l, b, w, h = _box(x0, y0, x1, y1)
    return (l, b, l + w, b + h)


# Shared UMAP window for a, e and f = the FULL extent of every plotted cell plus a
# small margin on each side. mpl-scatter-density's scatter_density() calls
# set_xlim(min(x), max(x)) on EVERY call, so the window an axes ends up with is
# whatever its LAST layer spans. The window is therefore set explicitly, after the
# last layer (umap_axes()).
UM_PAD = 0.015                                     # margin, fraction of the data span
_ux0, _ux1 = float(obs.umap1.min()), float(obs.umap1.max())
_uy0, _uy1 = float(obs.umap2.min()), float(obs.umap2.max())
_SPAN_X, _SPAN_Y = _ux1 - _ux0, _uy1 - _uy0        # 24.6 x 22.6 (scVI), the extent of record
UM_XLIM = (_ux0 - UM_PAD * _SPAN_X, _ux1 + UM_PAD * _SPAN_X)
UM_YLIM = (_uy0 - UM_PAD * _SPAN_Y, _uy1 + UM_PAD * _SPAN_Y)
print(f"  UMAP window: x {UM_XLIM[0]:.2f}..{UM_XLIM[1]:.2f}  y {UM_YLIM[0]:.2f}..{UM_YLIM[1]:.2f} "
      f"(data x {_ux0:.2f}..{_ux1:.2f}, y {_uy0:.2f}..{_uy1:.2f}; pad {UM_PAD:.1%})")

# UMAP axes are equal-aspect (window w/h = UM_ASP), so a mm box is only an upper
# bound: the drawn axes is the largest UM_ASP rectangle that fits, pinned to the
# box's top-left corner (anchor NW) so letters can be placed from it. The margin
# is proportional, so UM_ASP is the same 1.089 the data alone give.
UM_ASP = (UM_XLIM[1] - UM_XLIM[0]) / (UM_YLIM[1] - UM_YLIM[0])
# Density bins were tuned on 45 mm wide UMAPs at dpi=600, in the window each panel
# ACTUALLY had (its last layer's x extent, see above). Opacity = cells per bin (vs
# vmax), i.e. data units per bin = span / (panel width x dpi). To keep it equal to
# that figure's when the panel width or the window changes:
#     dpi = 600 * (45.1 / width) * (window span / reference window span)
UM_W_REF = 45.1


def _umap_geom(mm):
    x0, y0, x1, y1 = mm
    w = min(x1 - x0, (y1 - y0) * UM_ASP)
    return w, w / UM_ASP


def _umap_dpi(mm, x_last):
    """x_last = x of the panel's last scatter_density layer: its extent is the reference window."""
    _ref = float(np.max(x_last) - np.min(x_last))
    return 600 * UM_W_REF / _umap_geom(mm)[0] * (UM_XLIM[1] - UM_XLIM[0]) / _ref


def _letter(ax, letter, mm, lx, ly, eff=None):
    """Panel letter whose top-left sits at absolute (lx, ly) mm; mm = the axes box."""
    w, h = eff if eff is not None else (mm[2] - mm[0], mm[3] - mm[1])
    S.panel_label(ax, letter, dx=(lx - mm[0]) / w, dy=1 + (mm[1] - ly) / h)


def _reset_letter(sub, size=8):
    """S.tame() clamps every text in a Marsilea sub-figure to 5.4 pt, the panel letter
    included; put it back to the 8 pt of the other letters (as fig6_reuse.py does)."""
    for _t in sub.texts:
        if _t.get_gid() == "panel-letter":
            _t.set_fontsize(size)


# Letter tops per row (mm from the top of the figure).
L1, L2, L3 = 1.5, 84.0, 148.0
MM_A = (7, 4, 93, 78)
MM_B = (94, L1, 183, 81)
MM_C = (17, 90, 62, 135)
MM_D = (77, 90, 120, 135)
MM_E = (128, 90, 172, 135)
MM_F = (9, 153, 90, 214)
MM_G = (88, 149.5, 183, 220.5)
RECT_B = _rect(*MM_B)                      # left, bottom, right, top
RECT_G = _rect(*MM_G)


def umap_axes(ax):
    ax.set_xlim(*UM_XLIM); ax.set_ylim(*UM_YLIM)   # after the last scatter_density layer
    ax.set_xticks([]); ax.set_yticks([])
    S.despine(ax, keep=())
    ax.set_aspect("equal", anchor="NW")


# ================================================================ (a) UMAP ====
axa = fig.add_axes(_box(*MM_A), projection="scatter_density")
_letter(axa, "a", MM_A, 1.5, L1, _umap_geom(MM_A))
# A shuffled scatter of 1.55M points does not show density: shuffling only
# randomises WHICH point wins each pixel, so a region holding 200 cells and one
# holding 20,000 render identically once the marks overlap. mpl-scatter-density
# bins to the screen grid and ramps alpha with the count, so one density field
# per compartment stacks into a picture where opacity means cell number.
_a_layers = [c for c in sorted(ORDER, key=lambda k: -(obs.comp == k).sum())
             if (obs.comp == c).sum() >= 200]
_DPI_A = _umap_dpi(MM_A, obs.umap1.values[(obs.comp == _a_layers[-1]).values])
for _c in _a_layers:
    _m = (obs.comp == _c).values
    axa.scatter_density(obs.umap1.values[_m], obs.umap2.values[_m],
                        color=S.COMPARTMENT.get(_c, S.NEUTRAL),
                        vmin=0, vmax=4, dpi=_DPI_A, zorder=2)
print(f"  a: window left by the last layer was x {axa.get_xlim()[0]:.2f}..{axa.get_xlim()[1]:.2f}, "
      f"y {axa.get_ylim()[0]:.2f}..{axa.get_ylim()[1]:.2f} (clipped); using the full window")
axa.set_xlim(*UM_XLIM); axa.set_ylim(*UM_YLIM)      # before adjust_text / leaders read the axes

# Labels are placed by adjustText (the ggrepel port), which also avoids the AXES BOUNDS and
# the other labels' leader lines.
#
# A label sits at its compartment's median unless that spot is not really its
# own. The rule is computed, not a hand list: a compartment is "pushed" when fewer
# than half the cells within a window of its median belong to it, or when it is
# under 20k cells. Pushed labels walk outward over 24 directions, take the nearest
# near-empty spot, and are joined back by a leader.
_X, _Y = obs.umap1.values, obs.umap2.values
_bx0, _bx1 = np.percentile(_X, [0.1, 99.9]); _by0, _by1 = np.percentile(_Y, [0.1, 99.9])
_NB = 160
_Hall = np.histogram2d(_X, _Y, bins=_NB, range=[[_bx0, _bx1], [_by0, _by1]])[0]


def _win(H, x, y, w):
    i = int(np.clip((x - _bx0) / (_bx1 - _bx0) * _NB, 0, _NB - 1))
    j = int(np.clip((y - _by0) / (_by1 - _by0) * _NB, 0, _NB - 1))
    return H[max(i - w, 0):i + w + 1, max(j - w, 0):j + w + 1].sum()


def _push(x, y, taken):
    span = max(_bx1 - _bx0, _by1 - _by0)
    best = None
    for r in np.arange(0.10, 0.40, 0.03) * span:
        for th in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            px, py = x + r * np.cos(th), y + r * np.sin(th)
            if not (_bx0 + .04 * span < px < _bx1 - .04 * span
                    and _by0 + .03 * span < py < _by1 - .03 * span):
                continue
            if any(np.hypot(px - tx, py - ty) < 0.09 * span for tx, ty in taken):
                continue
            dens = _win(_Hall, px, py, 6)
            if best is None or dens < best[0]:
                best = (dens, px, py)
        # "near-empty" means under ~80 cells in a 13x13-bin window (~8% of the
        # span, about the label box).
        if best is not None and best[0] < 0.00005 * N:
            break
    return (x, y) if best is None else (best[1], best[2])


_texts, _px, _py, _pushed, _taken = [], [], [], [], []
for _c in sorted(ORDER, key=lambda k: -(obs.comp == k).sum()):
    _m = (obs.comp == _c).values
    # "Unresolved" is not a cell type, so a leader pointing at its median says nothing.
    # The cells stay; only the label goes.
    if _m.sum() < 500 or _c == "Unresolved":
        continue
    _x0, _y0 = float(np.median(_X[_m])), float(np.median(_Y[_m]))
    _Hc = np.histogram2d(_X[_m], _Y[_m], bins=_NB,
                         range=[[_bx0, _bx1], [_by0, _by1]])[0]
    _purity = _win(_Hc, _x0, _y0, 4) / max(_win(_Hall, _x0, _y0, 4), 1)
    _kw = dict(fontsize=4.0, fontweight="bold", ha="center", va="center",
               color=S.on_color(S.COMPARTMENT.get(_c, S.NEUTRAL)), zorder=6,
               bbox=dict(fc=S.COMPARTMENT.get(_c, S.NEUTRAL), ec="white", lw=0.4,
                         boxstyle="round,pad=0.13", alpha=0.94))
    if _purity < 0.5 or _m.sum() < 20_000:
        _lx, _ly = _push(_x0, _y0, _taken)
        _taken.append((_lx, _ly))
        axa.plot([_x0, _lx], [_y0, _ly], color=S.INK, lw=0.45, zorder=5,
                 solid_capstyle="round")
        axa.scatter([_x0], [_y0], s=2.2, color=S.INK, zorder=5, linewidths=0)
        _pushed.append(axa.text(_lx, _ly, _c, **_kw))
        print(f"  label {_c}: pushed (purity {_purity:.2f}, n={_m.sum():,})")
    else:
        _px.append(_x0); _py.append(_y0)
        _texts.append(axa.text(_x0, _y0, _c, **_kw))
adjust_text(_texts, x=_px, y=_py, ax=axa, objects=_pushed,
            arrowprops=dict(arrowstyle="-", lw=0.4, color=S.INK_SOFT,
                            shrinkA=0, shrinkB=2),
            expand=(1.15, 1.35), force_text=(0.4, 0.6), max_move=None)
umap_axes(axa)
print(f"  a: {N:,} cells, scVI embedding")

# ======================================================== (e) mixing entropy ===
axb = fig.add_axes(_box(*MM_E), projection="scatter_density")
_letter(axb, "e", MM_E, 123.5, L2, _umap_geom(MM_E))
# Study-mixing entropy, drawn as the SAME point cloud as a and f.
#
# The statistic is local, per CELL: each cell's own kNN neighbourhood.
#     H(study | 30 nearest neighbours in scVI space) / log(min(12, k+1))
# Because it is per CELL, it draws as a scatter with no tiling at any zoom, and the
# normalisation ceiling is constant because k is. Precomputed by
# compute_percell_entropy.py on a 294k subsample (the same cache Fig. 7c uses).
studies = obs.study.astype(str).values
uniq = pd.unique(studies)
pce = pd.read_parquet(C / "percell_entropy.parquet")
pce = pce[pce.scvi1.notna() & pce.scvi2.notna() & pce.scvi_entropy.notna()]
ELO, EHI = (float(np.nanpercentile(pce.scvi_entropy, q)) for q in (2, 98))
shb = np.random.default_rng(1).permutation(len(pce))
# Same binning argument as a: at 294k points the scatter's overlap hides how
# many cells sit behind each entropy value. scatter_density bins to the screen
# grid; c= carries the MEAN entropy per bin, so colour is the statistic and the
# bin is the unit, with no point painting over another.
sc = axb.scatter_density(pce.scvi1.values, pce.scvi2.values,
                         c=pce.scvi_entropy.values, cmap=S.CMAP_MIX,
                         vmin=ELO, vmax=EHI, dpi=_umap_dpi(MM_E, pce.scvi1.values), zorder=2)
print(f"  e: window left by the last layer was x {axb.get_xlim()[0]:.2f}..{axb.get_xlim()[1]:.2f}, "
      f"y {axb.get_ylim()[0]:.2f}..{axb.get_ylim()[1]:.2f}")
umap_axes(axb)
# inset, not fig.colorbar(ax=...): the latter steals width from the cell, and
# with equal-aspect axes a gap opens up between the map and its own bar.
cb = fig.colorbar(sc, cax=axb.inset_axes([1.03, 0.14, 0.035, 0.72]))
# label above the bar, not rotated beside it (a rotated label would run into the neighbouring panel)
cb.ax.set_title("study mixing\nentropy", fontsize=4.6, color=S.INK,
                pad=3, linespacing=1.25)
# The colour-bar end labels are DRAWN as two text artists, not ticked:
# Colorbar._reset_locator_formatter_scale fires whenever the mappable's norm changes,
# and mpl-scatter-density finalises its norm at draw time, which would discard a
# FixedFormatter or FuncFormatter and fall back to the default tick labels.
cb.set_ticks([])
for _v, _y, _va in ((EHI, 1.0, "top"), (ELO, 0.0, "bottom")):
    cb.ax.text(1.45, _y, f"{_v:.2f}", transform=cb.ax.transAxes,
               ha="left", va=_va, fontsize=4.5, color=S.INK)
cb.ax.tick_params(labelsize=4.5, length=1.5); cb.outline.set_linewidth(0.4)
print(f"  e: {len(uniq)} studies")

# ============================================================ (f) UMAP HPV ====
axc = fig.add_axes(_box(*MM_F), projection="scatter_density")
_letter(axc, "f", MM_F, 1.5, L3, _umap_geom(MM_F))
hp = obs.hpv_status.values       # Positive / Negative / Unlabelled, from the metadata table (above)
# Three classes, so three density fields -- and unlike the shuffled scatter,
# a region where positives and negatives genuinely overlap now reads as a blend
# instead of whichever class happened to be drawn last.
_DPI_F = _umap_dpi(MM_F, obs.umap1.values[hp == "Positive"])   # Positive is drawn last
for _k in ["Unlabelled", "Negative", "Positive"]:
    _m = hp == _k
    if _m.sum() < 200:
        continue
    axc.scatter_density(obs.umap1.values[_m], obs.umap2.values[_m],
                        color=S.HPV_MARK[_k], vmin=0, vmax=4,
                        dpi=_DPI_F, zorder=2)
print(f"  f: window left by the last layer was x {axc.get_xlim()[0]:.2f}..{axc.get_xlim()[1]:.2f}, "
      f"y {axc.get_ylim()[0]:.2f}..{axc.get_ylim()[1]:.2f}")
umap_axes(axc)
for _n, _ax, _px_, _py_ in (("a", axa, obs.umap1, obs.umap2), ("e", axb, pce.scvi1, pce.scvi2),
                            ("f", axc, obs.umap1, obs.umap2)):
    _l, _r = _ax.get_xlim(); _b, _t = _ax.get_ylim()
    assert _l < _px_.min() and _px_.max() < _r and _b < _py_.min() and _py_.max() < _t, f"UMAP {_n} clips data"
    print(f"  {_n}: xlim {_l:.3f}..{_r:.3f} ylim {_b:.3f}..{_t:.3f} contain data "
          f"x {_px_.min():.3f}..{_px_.max():.3f} y {_py_.min():.3f}..{_py_.max():.3f}; dpi {({'a': _DPI_A, 'f': _DPI_F}.get(_n) or _umap_dpi(MM_E, pce.scvi1.values)):.0f}")
axc.legend(handles=[plt.Line2D([], [], marker="o", ls="", ms=3, color=S.HPV_MARK[k],
                               label=("HPV " + k.lower()) if k != "Unlabelled"
                               else "unlabelled")
                    for k in ["Positive", "Negative", "Unlabelled"]],
           loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3,
           fontsize=5, handletextpad=0.25, columnspacing=0.9)

# The shared compartment key is omitted: a carries in-plot labels and b's spine
# names every compartment down its left edge.


# ==================================================================
# Annotation provenance -- feeds panels b, c and d
# ==================================================================
# The atlas ships three voter columns; the popV column carries a single level
# ("Unknown") for all 1,586,161 cells, so the consensus is a two-voter consensus
# and the panels show two voters.
ann = pd.read_parquet(C / "annotation.parquet")
CT = ann.celltypist_coarse_h.astype(str)
MK = ann.marker_coarse_h.astype(str)
CONS = ann.consensus_coarse.astype(str)
known = (CT != "Unknown") & (MK != "Unknown")


def _kappa(x, y):
    labs = sorted(set(x) | set(y))
    idx = {l: k for k, l in enumerate(labs)}
    M = np.zeros((len(labs), len(labs)))
    np.add.at(M, (x.map(idx).values, y.map(idx).values), 1)
    n = M.sum()
    po = np.trace(M) / n
    pe = ((M.sum(0) / n) * (M.sum(1) / n)).sum()
    return (po - pe) / (1 - pe), po, M, labs


K_ALL, PO_ALL, _, _ = _kappa(CT, MK)
K_KNOWN, PO_KNOWN, CONF_M, CONF_LABS = _kappa(CT[known], MK[known])

# ================ (b) one compartment spine ==============
# Aligned tracks on one spine: compartment size, study mix, confidence tier and
# two-voter agreement, all keyed to the same ten compartments.
# The study track shows "which studies make up this compartment": the counts of a
# study-by-compartment table, transposed. Study SIZE is Figure 1c's subject.
_n_comp = obs.comp.value_counts().reindex(ORDER).fillna(0)
_stu = pd.crosstab(obs.comp, obs.study).reindex(index=ORDER).fillna(0)
_stu_order = STUDY_RANK            # unfiltered ranking (see above)
_stu = _stu.reindex(columns=_stu_order, fill_value=0)
_stu = _stu.div(_stu.sum(axis=1), axis=0)
TIER = ["high", "single_method", "low", "unresolved"]
TIER_COL = {"high": S.IMMUNE[0], "single_method": S.IMMUNE[2],
            "low": S.IMMUNE[4], "unresolved": S.NEUTRAL}
_ct = (obs.groupby(["comp", "confidence"], observed=True).size()
          .unstack(fill_value=0).reindex(index=ORDER).fillna(0))
_ct = _ct.reindex(columns=TIER, fill_value=0)
_ct = _ct.div(_ct.sum(axis=1), axis=0)
# Unresolved is excluded from agreement scoring.
_CONSC = CONS.str.replace("_", " ")
_agree = []
for _c in ORDER:
    _m = (_CONSC == _c).values
    _agree.append(np.nan if (_c == "Unresolved" or _m.sum() < 500)
                  else float((CT[_m] == MK[_m]).mean()))
_agree = np.array(_agree, dtype=float)

subd = S.marsilea_cell(fig, RECT_B, "b", dx=0.002, dy=1.0)
# Marsilea anchors the board to the BOTTOM of its cell (bars end at the rect bottom) and
# lets it overflow upward, so the first row (T cell) would start level with the page
# top, i.e. level with the letter. 1.96 in instead of 2.15 in pulls the top of the bars
# ~4.8 mm below the letter line, where a's UMAP starts, so b sits above its panel.
hd = ma.WhiteBoard(width=0.05, height=1.96, init_main=False)
hd.add_left(mp.Labels(ORDER, fontsize=_FS), pad=.02)
hd.add_right(mp.Bar(_n_comp.values / 1e3, color=S.BLUE,
                    label="cells (thousands)", label_props=dict(fontsize=_FS)),
             size=.55, pad=.10)
# Twelve studies in one bar need an identity palette, not a single-hue ramp (which
# would also share the confidence track's blue). S.STUDY is a validated 12-slot
# identity palette built outside every lineage hue; its list order IS the stack order.
# White hairlines between segments are the relief its four light slots need.
assert len(_stu_order) <= len(S.STUDY), "more studies than STUDY slots"
hd.add_right(mp.StackBar((_stu.T * 100).values, items=_stu_order,
                         colors=S.STUDY[:len(_stu_order)],
                         width=0.72, label="studies (%)",
                         label_props=dict(fontsize=_FS),
                         edgecolor="white", linewidth=0.25,
                         legend_kws=dict(title="study", fontsize=_FSS, size=0.45,
                                         ncol=2)),
             size=.50, pad=.10)
hd.add_right(mp.StackBar((_ct.T * 100).values, items=TIER,
                         colors=[TIER_COL[t] for t in TIER], width=0.72,
                         label="confidence (%)", label_props=dict(fontsize=_FS),
                         legend_kws=dict(title="confidence", fontsize=_FSS,
                                         size=0.45)),
             size=.50, pad=.20)
hd.add_right(mp.Numbers(np.where(np.isnan(_agree), 0.0, _agree),
                        color=S.light(S.VERM, 0.35),
                        fmt="{:.2f}", label="two-voter agreement",
                        label_props=dict(fontsize=_FS)),
             size=.55, pad=.30)
# pad .14: the two-column study legend is short, so its titles would ride up into "cells (thousands)" / "confidence (%)".
hd.add_legends(side="bottom", stack_by="col", stack_size=1, pad=.19,
               legend_spacing=5, stack_spacing=8)
S.render_in(hd, subd, base=_FS)
_reset_letter(subd)
# Numbers has no nan handling: the nan above is forced to 0.0 to give it a
# bar length, so the Unresolved label is blanked after render (Unresolved is
# excluded from agreement scoring).
_nanrows = {i for i, v in enumerate(_agree) if np.isnan(v)}
if _nanrows:
    import matplotlib.text as _mt2
    for _ax in subd.axes:
        _tx = [t for t in _ax.findobj(_mt2.Text)
               if re.fullmatch(r"\d\.\d{2}", t.get_text())]
        if len(_tx) == len(_agree):
            _byrow = sorted(_tx, key=lambda t: -t.get_window_extent().y0)
            for _i in _nanrows:
                _byrow[_i].set_text("n/a")
                _byrow[_i].set_color(S.INK_SOFT)
            break

# ============================================================= (g) dot plot ====
# Marsilea's SizedHeatmap: a grid whose marks carry size AND colour, with its own
# legends. group_rows bands the markers by the lineage they mark, so the diagonal
# block structure is drawn.
MARK_LINEAGE = [
    ("CD3D", "T cell"), ("CD3E", "T cell"), ("TRAC", "T cell"),
    ("NKG7", "NK"), ("GNLY", "NK"), ("KLRD1", "NK"),
    ("MS4A1", "B cell"), ("CD79A", "B cell"), ("IGHM", "B cell"),
    ("LYZ", "Myeloid"), ("CD68", "Myeloid"), ("CST3", "Myeloid"),
    ("TPSAB1", "Mast"), ("CPA3", "Mast"),
    ("EPCAM", "Epithelial"), ("KRT5", "Epithelial"), ("KRT14", "Epithelial"),
    ("COL1A1", "Fibroblast"), ("DCN", "Fibroblast"), ("LUM", "Fibroblast"),
    ("PECAM1", "Endothelial"), ("VWF", "Endothelial"), ("CLDN5", "Endothelial"),
    ("RGS5", "Pericyte"), ("ACTA2", "Pericyte"),
]
MARK_ORDER = [g for g, _ in MARK_LINEAGE]
LIN_OF = dict(MARK_LINEAGE)
LIN_ORDER = ["T cell", "NK", "B cell", "Myeloid", "Mast",
             "Epithelial", "Fibroblast", "Endothelial", "Pericyte"]

mk = pd.read_parquet(C / "marker_expr.parquet")
mk["comp"] = mk.compartment.astype(str).str.replace("_", " ")
# Columns follow the row groups, so each marker set sits on the diagonal
# against its own compartment; Unresolved, not a lineage, goes last.
COMP_E = ([c for c in LIN_ORDER if c in ORDER] +
          [c for c in ORDER if c not in LIN_ORDER])
mk = mk[mk.gene.isin(MARK_ORDER) & mk.comp.isin(COMP_E)]
_pct = (mk.pivot(index="gene", columns="comp", values="pct")
          .reindex(index=MARK_ORDER, columns=COMP_E).fillna(0).values)
_expr = (mk.pivot(index="gene", columns="comp", values="mean_expr")
           .reindex(index=MARK_ORDER, columns=COMP_E).fillna(0).values)

sube = S.marsilea_cell(fig, RECT_G, "g", dx=0.002, dy=1 + (MM_G[1] - L3) / (MM_G[3] - MM_G[1]))
# Marsilea's default sizes=(1, 200) is a marker AREA in pt^2, so the largest dot
# is sqrt(200) ~ 14.1 pt across. The row pitch here is HE_IN / 25 markers = 8.2 pt,
# so the area is capped so the widest dot is ~85% of the row pitch, and every mark gets
# a hairline white rim so near-neighbours still read as two marks.
HE_IN = 2.30                     # dot-plot body height, inches
_PITCH = HE_IN / 25 * 72         # pt between marker rows
_DMAX = 0.85 * _PITCH            # largest dot diameter, pt
he = ma.SizedHeatmap(size=_pct, color=_expr, cmap=S.CMAP_EXPR,
                     sizes=(2.0, _DMAX ** 2), edgecolor="white", linewidth=0.25,
                     width=1.40, height=HE_IN,
                     size_legend_kws=dict(title="% cells", show_at=[0.25, 0.5, 0.75, 1.0]),
                     color_legend_kws=dict(title="mean log1p expr"))
he.add_left(mp.Labels(MARK_ORDER, fontsize=4.2), pad=.03)
he.add_bottom(mp.Labels(COMP_E, fontsize=4.6, rotation=90), pad=.03)
he.group_rows([LIN_OF[g] for g in MARK_ORDER], order=LIN_ORDER)
he.add_left(mp.Chunk(LIN_ORDER,
                     [S.COMPARTMENT.get(l, S.NEUTRAL) for l in LIN_ORDER],
                     rotation=0, fontsize=3.8), size=.37, pad=.04)
he.add_legends(side="right", stack_size=1, pad=.05)
S.render_in(he, sube, base=_FS)
import matplotlib.text as _mt
for _t in sube.findobj(_mt.Text):
    _v = _t.get_text()
    if re.fullmatch(r"\d+\.\d{3,}", _v):
        _t.set_text(f"{float(_v):.0f}%")
_reset_letter(sube)
# Marsilea sizes the legend column from its pre-tame font sizes (S.tame later clamps
# them), so that axes stays ~59 mm wide while the legends it holds are ~33 mm. Its
# empty remainder would run past the right edge of the canvas and, being in the
# layout, make savefig(bbox_inches="tight") pad the figure with blank on the right.
# It is narrowed to the canvas; the legends are anchored to its left edge, so they do not move.
_rend = fig.canvas.get_renderer()
for _ax in sube.axes:
    if _ax.get_window_extent(_rend).x1 > fig.bbox.width + 2:
        _p = _ax.get_position()
        _ax.set_position([_p.x0, _p.y0, 1.0 - _p.x0 - 0.5 / FW, _p.height])

# ================================================ (c) voter confusion matrix ====
axi = fig.add_axes(_box(*MM_C))
_letter(axi, "c", MM_C, 1.0, L2)
# Rows and columns follow g's LINEAGE order, not alphabetical: the two panels sit
# in the same figure and both have a diagonal, so the sequence reads the same in both.
# Anything outside the lineage list would go last, as in g.
_g_labs = ([l for L in LIN_ORDER for l in CONF_LABS if l.replace("_", " ") == L]
           + [l for l in CONF_LABS if l.replace("_", " ") not in LIN_ORDER])
_gi = [CONF_LABS.index(l) for l in _g_labs]
Mi = CONF_M[np.ix_(_gi, _gi)]
short = [l.replace("_", " ") for l in _g_labs]
with np.errstate(divide="ignore"):
    Md = np.where(Mi > 0, np.log10(Mi), np.nan)
imi = axi.imshow(Md, cmap=S.CMAP_COUNT, aspect="auto")
axi.set_xticks(range(len(short))); axi.set_xticklabels(short, rotation=90, fontsize=4.4)
axi.set_yticks(range(len(short))); axi.set_yticklabels(short, fontsize=4.4)
axi.set_xlabel("marker score", fontsize=5.5, labelpad=1.0)
axi.set_ylabel("CellTypist", fontsize=5.5)
# Ring the diagonal rather than printing 100 numbers.
for k in range(len(short)):
    axi.add_patch(Rectangle((k - 0.5, k - 0.5), 1, 1, fill=False,
                            edgecolor=S.VERM, linewidth=0.6, zorder=4))
# CellTypist's model has no Pericyte class, so its row is structurally empty (0 cells).
# It is filled solid light gray (S.ABSENT = INK_300, NEUTRAL hairline edge), the figure's
# one vocabulary for absence (no hatching).
for k, lab in enumerate(_g_labs):
    if Mi[k].sum() == 0:
        axi.add_patch(Rectangle((-0.5, k - 0.5), len(_g_labs), 1,
                                facecolor=S.ABSENT, edgecolor=S.NEUTRAL,
                                linewidth=0.4, zorder=3))
    if Mi[:, k].sum() == 0:
        axi.add_patch(Rectangle((k - 0.5, -0.5), 1, len(_g_labs),
                                facecolor=S.ABSENT, edgecolor=S.NEUTRAL,
                                linewidth=0.4, zorder=3))
# Vertical inset on the right, so "marker score" and the bar's tick values do not
# overprint the rotated tick labels.
cbi = fig.colorbar(imi, cax=axi.inset_axes([0.0, 1.035, 0.40, 0.026]),
                   orientation="horizontal")
cbi.set_ticks(range(6))     # the narrower bar would otherwise auto-thin to 0, 2, 4
cbi.ax.xaxis.set_ticks_position("top")
cbi.ax.tick_params(labelsize=4.2, length=1.5, pad=1)
cbi.outline.set_linewidth(0.4)
axi.text(0.43, 1.035, "log$_{10}$ cells", transform=axi.transAxes,
         fontsize=4.8, va="bottom", ha="left", color=S.INK)

# ======================================= (d) does the score PREDICT error? ===
# Not a restatement of c. Panel c shows WHICH labels the two voters confuse;
# this asks whether the confidence score the atlas ships can tell you in
# advance that a given cell is one of them -- a different question, and the
# only one of the two a reuser can act on when filtering.
#
# A calibration curve: at a given marker score, the agreement to expect, and the
# dot area says how many cells sit there.
axj = fig.add_axes(_box(*MM_D))
_letter(axj, "d", MM_D, 62.0, L2)
vj = ann.marker_score_max.astype(float).values
okj = known.values & np.isfinite(vj)
agr = (CT == MK).values[okj].astype(float)
vj = vj[okj]
EDG = np.linspace(0, 3.2, 17)
midj = 0.5 * (EDG[:-1] + EDG[1:])
bj = np.clip(np.digitize(vj, EDG) - 1, 0, len(midj) - 1)
nb = np.bincount(bj, minlength=len(midj)).astype(float)
ab = np.bincount(bj, weights=agr, minlength=len(midj))
keep = nb >= 500                       # bins too thin to estimate a rate
rate = np.divide(ab, nb, out=np.full_like(nb, np.nan), where=nb > 0)
SMAX = 54.0
axj.axhline(PO_KNOWN, color=S.VERM, lw=0.8, ls=(0, (2.5, 1.5)), zorder=2)
axj.annotate(f"pooled {PO_KNOWN:.2f}", xy=(0.06, PO_KNOWN), xytext=(0, 2),
             textcoords="offset points", fontsize=4.6, color=S.VERM,
             va="bottom", ha="left")
# DIAG, not BLUE: this curve is a diagnostic of the annotation, the same job
# e's purple does for the integration, and blue is already used three times
# in this figure (the count ramp in c, the immune lineages in a and g).
axj.plot(midj[keep], rate[keep], color=S.DIAG, lw=0.9, zorder=3)
axj.scatter(midj[keep], rate[keep], s=nb[keep] / nb.max() * SMAX + 2.5,
            color=S.DIAG, linewidths=0.3, edgecolors="white", zorder=4)
axj.set_xlabel("marker score (max)")
axj.set_ylabel("two-voter agreement")
axj.set_xlim(0, 3.2); axj.set_ylim(0, 1.04)
axj.set_xticks(np.arange(0, 3.01, 0.5))     # explicit ticks: 0 to 3 in steps of 0.5
axj.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
hj = [plt.Line2D([], [], marker="o", ls="", color=S.DIAG,
                 ms=np.sqrt(f * nb.max() / nb.max() * SMAX + 2.5),
                 label=f"{int(round(f * nb.max() / 1000)):,}k")
      for f in (0.25, 0.6, 1.0)]
axj.legend(handles=hj, loc="lower right", bbox_to_anchor=(1.01, 0.045),
           title="cells / bin", title_fontsize=4.4, fontsize=4.4,
           # swatch diameters run to ~7.5 pt; labelspacing is in FONT units
           # (4.4 pt), so handletextpad 0.95 keeps the circles apart.
           labelspacing=1.15, handletextpad=0.95, borderpad=0.2, frameon=False)
axj.grid(axis="y"); axj.set_axisbelow(True)
S.despine(axj)

import page_fit
page_fit.fit_width(fig)     # saved page exactly 183 mm (Nature double column), centred on the ink
print("writing", S.save(fig, str(OUT / "Figure3_atlas")))
