#!/usr/bin/env python
"""Figure 5 -- Validation and reliability. 6 panels, Nature double column.

Row 1 is scored against the consensus labels the pipeline produced; row 2 uses
author-reported HPV status, allele-aware CNV and viral reads, none of which sees the
marker/CellTypist labels.

a  matrix      leave-one-study-out recall, study x compartment, with its two
               marginals (per-study accuracy / macro-F1; per-compartment
               median recall)
b  dots        per compartment: marker AUROC (left) and Puram 2017
               transfer recall (right)
c  ECDF        P(viral UMIs >= k) per cell, malignant vs normal epithelium
d  dots        Numbat aneuploid call rate by cell class, 12 samples
e  dumbbell    median per-sample composition, HPV+ vs HPV- tumour tissue

Panels carry no prose.
Environment: HNSCOPE_RELEASE_DIR, HNSCOPE_INPUTS_DIR, HNSCOPE_CACHE_DIR, HNSCOPE_OUT_DIR (hnscope_style.py; README.md, section 'Figures'), HNSCOPE_DRAFT=1 (PNG only).
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from scipy.stats import mannwhitneyu

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

C = S.cache_dir()
# the Technical Validation statistics (validation/); the per-cell HPV tag comes from validation/v3_percell_tag.py
V = V3S = S.stats_dir()
OUT = S.out_dir()
S.use_style()

nice = lambda x: str(x).replace("_", " ")
col_of = lambda c: S.COMPARTMENT.get(nice(c), S.NEUTRAL)
LIN = ["T_cell", "NK", "B_cell", "Myeloid", "Mast",
       "Epithelial", "Fibroblast", "Endothelial", "Pericyte"]     # = Fig 3e/g
NMIN = 500      # Fig 3's rule: a per-study class under 500 cells is not a rate

loso = pd.read_csv(V / "loso_concordance.csv")
# per-sample labels come from the release tables (S.META_DIR), never from the atlas obs
meta = pd.read_csv(S.META_DIR / "metadata.tsv", sep="\t")
print(f"  release metadata: {S.META_DIR} (metadata.tsv sha256 "
      f"{hashlib.sha256((S.META_DIR / 'metadata.tsv').read_bytes()).hexdigest()[:12]})")
# The dumbbell panel (e) is scored on the author-reported label; hpv_status_flag is read from the release metadata tables.
assert "hpv_status_flag" in meta.columns, \
    (f"{S.META_DIR}/metadata.tsv is not the release metadata table (no hpv_status_flag column); "
     "point HNSCOPE_RELEASE_DIR at the deposited release or HNSCOPE_METADATA_DIR at the metadata tables")
_geo = (meta.dropna(subset=["geo_series"]).drop_duplicates("study_accession")
            .set_index("study_accession").geo_series.to_dict())
loso["study"] = loso.study.map(lambda x: _geo.get(x, x))
losoc = pd.read_csv(V / "loso_per_compartment.csv")
losoc["study"] = losoc.study.map(lambda x: _geo.get(x, x))
auroc = pd.read_csv(V / "marker_auroc.csv")
puram = pd.read_csv(V / "puram_transfer_concordance.csv")
obs = pd.read_parquet(C / "obs.parquet")

fig = plt.figure(figsize=(S.W2, 142 * S.MM))
# hspace is a fraction of the mean row height; 0.30 leaves just the room a's
# rotated column labels and row 2's letters need, and no band of void.
gs = GridSpec(2, 12, figure=fig, height_ratios=[1.25, 1.0],
              hspace=0.30, wspace=1.0,
              left=0.070, right=0.975, top=0.965, bottom=0.070)


def letter_at(ax, letter, x_fig, dy=1.10):
    """Panel letter at an absolute figure x (the left edge of the panel's
    label column), so letters do not depend on how wide the axes ended up."""
    _p = ax.get_position()
    return S.panel_label(ax, letter, dx=(x_fig - _p.x0) / _p.width, dy=dy)


# ================================================ (a) LOSO matrix + marginals ===
# One 12 x 9 recall matrix with its row and column marginals (per-study accuracy /
# macro-F1; per-compartment median recall); the matrix shows which study drives an
# outlier. Cells under NMIN true cells are solid light gray, not coloured.
R = losoc.pivot(index="study", columns="compartment", values="recall").reindex(columns=LIN)
Nn = losoc.pivot(index="study", columns="compartment", values="n_true").reindex(columns=LIN)
srt = loso.sort_values("accuracy", ascending=False)
R, Nn = R.loc[srt.study], Nn.loc[srt.study]
Rm = R.mask(Nn < NMIN)
gsa = GridSpecFromSubplotSpec(2, 2, subplot_spec=gs[0, :6],
                              width_ratios=[1.0, 0.40], height_ratios=[0.30, 1.0],
                              wspace=0.05, hspace=0.06)
axa = fig.add_subplot(gsa[1, 0])
axat = fig.add_subplot(gsa[0, 0], sharex=axa)
axar = fig.add_subplot(gsa[1, 1], sharey=axa)
X_A = axa.get_position().x0 - 0.055           # left edge of a's row labels
letter_at(axat, "a", X_A, dy=1.45)
# vmin 0.5: the colour ramp spans 0.5-1
ima = axa.imshow(Rm.values, cmap=S.CMAP_META, vmin=0.5, vmax=1, aspect="auto")
for i in range(Rm.shape[0]):
    for j in range(Rm.shape[1]):
        if Nn.values[i, j] < NMIN:
            axa.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=S.ABSENT,
                                    edgecolor="white", linewidth=0.3, zorder=3))
        elif R.values[i, j] < 0.8:
            axa.text(j, i, f"{R.values[i, j]:.2f}", ha="center", va="center",
                     fontsize=3.8, color=S.INK, zorder=4)
axa.set_xticks(range(len(LIN))); axa.set_xticklabels([nice(c) for c in LIN],
                                                     rotation=90, fontsize=4.4)
axa.set_yticks(range(len(R))); axa.set_yticklabels(R.index, fontsize=4.4)
axa.tick_params(length=0)
S.despine(axa, keep=())
med = Rm.median(axis=0)
axat.scatter(range(len(LIN)), med.values, s=13,
             color=[col_of(c) for c in LIN], zorder=3, edgecolors="white",
             linewidths=0.3)
axat.vlines(range(len(LIN)), 0, med.values, color=S.GRID, lw=0.8, zorder=1)
axat.set_ylim(0, 1.08); axat.set_yticks([0, 0.5, 1.0])
axat.tick_params(axis="x", labelbottom=False, length=0)
axat.tick_params(axis="y", labelsize=4.2)
axat.set_ylabel("median\nrecall", fontsize=4.4, linespacing=1.1)
axat.grid(axis="y"); axat.set_axisbelow(True); S.despine(axat, keep=("left",))
yy = np.arange(len(srt))
axar.hlines(yy, srt.macro_f1, srt.accuracy, color=S.GRID, lw=1.2, zorder=1)
axar.scatter(srt.macro_f1, yy, s=10, color=S.INK_400, zorder=3, label="macro-F1")
axar.scatter(srt.accuracy, yy, s=10, color=S.RULE, zorder=3, label="accuracy")
_medacc = float(srt.accuracy.median())
axar.axvline(_medacc, color=S.VERM, lw=0.7, ls=(0, (3, 2)), zorder=2)
axar.set_xlim(0.55, 1.02); axar.set_xticks([0.6, 0.8, 1.0])
axar.tick_params(axis="y", labelleft=False, length=0)
axar.tick_params(axis="x", labelsize=4.2)
axar.set_xlabel("held-out study score", fontsize=4.4)
axar.grid(axis="x"); axar.set_axisbelow(True); S.despine(axar, keep=("bottom",))
axar.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=4.0,   # empty upper-left: no points left of x~0.78 in the top rows
            handletextpad=0.2, borderpad=0.2, frameon=False)
axac = fig.add_subplot(gsa[0, 1]); axac.set_axis_off()
cba = fig.colorbar(ima, cax=axac.inset_axes([0.15, 0.40, 0.70, 0.18]),
                   orientation="horizontal")
cba.ax.tick_params(labelsize=4.0, length=1.5, pad=1); cba.outline.set_linewidth(0.4)
cba.set_ticks([0.5, 0.75, 1.0])
cba.ax.set_title("LOSO recall", fontsize=4.4, pad=2, color=S.INK)
print(f"  a: median accuracy {_medacc:.4f}; cells scored {int(Nn.values.sum()):,}")

# ======================== (b) per compartment: marker AUROC | Puram recall ====
# One compartment axis, two panels. Left: AUROC of the best-scoring L1 marker set.
# Right: Puram 2017 transfer recall against the marker labels; classes the
# reference cannot train are drawn solid light gray, in a "not scored" column.
gsb = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, 6:],
                              width_ratios=[0.34, 1.0, 1.05], wspace=0.22)
axb1 = fig.add_subplot(gsb[0, 1])
axb2 = fig.add_subplot(gsb[0, 2], sharey=axb1)
X_B = fig.add_subplot(gsb[0, 0]).get_position().x0
fig.delaxes(fig.axes[-1])
letter_at(axb1, "b", X_B)
a1 = (auroc[(auroc.level == "L1") & auroc.auroc.notna()]
      .sort_values("auroc").groupby("coarse", as_index=False).last())
a1 = a1.set_index("coarse").reindex(LIN)
yy = np.arange(len(LIN))[::-1]
# Bars from 0.5, which is not an arbitrary origin: 0.5 is AUROC chance, so
# bar length is "separation above chance". Each bar fades from near-white at
# the chance line to the compartment's full colour at its end -- a gradient
# image clipped to the bar's rectangle.
from matplotlib.colors import LinearSegmentedColormap as _LSC
_HB = 0.62
_grad = np.linspace(0, 1, 256)[None, :]
for y, c, v in zip(yy, LIN, a1.auroc):
    _bar = Rectangle((0.5, y - _HB / 2), v - 0.5, _HB, facecolor="none",
                     edgecolor="none", zorder=2)
    axb1.add_patch(_bar)
    _im = axb1.imshow(_grad, extent=[0.5, v, y - _HB / 2, y + _HB / 2],
                      aspect="auto", zorder=2, interpolation="bicubic",
                      cmap=_LSC.from_list("g", [S.light(col_of(c), 0.88), col_of(c)]))
    _im.set_clip_path(_bar)
    axb1.text(v - 0.012, y, f"{v:.3f}", fontsize=4.0, va="center", ha="right",
              color=S.on_color(col_of(c)), zorder=4)
axb1.set_ylim(-0.6, len(LIN) - 0.4)
axb1.axvline(0.8, color=S.VERM, lw=0.7, ls=(0, (3, 2)), zorder=3)
axb1.set_yticks(yy); axb1.set_yticklabels([nice(c) for c in LIN], fontsize=4.6)
axb1.set_xlabel("marker AUROC"); axb1.set_xlim(0.5, 1.02)
axb1.set_xticks([0.5, 0.8, 1.0])
axb1.grid(axis="x"); axb1.set_axisbelow(True); S.despine(axb1)
print("  b: marker sets", dict(zip(LIN, a1.celltype)))

pu = puram[(puram.reference == "marker_coarse_INDEPENDENT")
           & (~puram.compartment.astype(str).str.upper().str.contains("ALL"))]
pu = pu.set_index("compartment").reindex(LIN)
VALID = {"Epithelial"}
def _clear(size, lw):
    # label offset in points: marker radius (scatter s = area in pt^2) + half edge + 1.6 pt gap,
    # one rule for every labelled point so no value label touches its marker
    return float(np.sqrt(size) / 2 + lw / 2 + 1.6)
smax = float(pu.puram_ref_cells.max())
for y, c in zip(yy, LIN):
    r = pu.loc[c]
    axb2.hlines(y, 0, 1.0, color=S.INK_100, lw=0.5, zorder=0)
    if pd.isna(r.recall) or not bool(r.puram_powered):
        n = 0 if pd.isna(r.puram_ref_cells) else float(r.puram_ref_cells)
        axb2.scatter([1.16], [y], s=8 + 120 * (n / smax) ** 0.55, facecolor=S.ABSENT,
                     zorder=3, edgecolors=S.NEUTRAL, linewidths=0.6)
        continue
    size = 8 + 120 * (float(r.puram_ref_cells) / smax) ** 0.55
    if c in VALID:
        axb2.scatter([r.recall], [y], s=size, color=col_of(c), zorder=3,
                     edgecolors="white", linewidths=0.5)
        axb2.annotate(f"{r.recall:.3f}", (r.recall, y), xytext=(-_clear(size, 0.5), 0),
                      textcoords="offset points", va="center", ha="right",
                      fontsize=4.0, color=S.INK)
    else:
        axb2.scatter([r.recall], [y], s=size, facecolor="white", zorder=3,
                     edgecolors=col_of(c), linewidths=0.8)
        axb2.annotate(f"{r.recall:.3f}", (r.recall, y), xytext=(_clear(size, 0.8), 0),
                      textcoords="offset points", va="center", ha="left",
                      fontsize=4.0, color=S.INK_SOFT)
axb2.tick_params(axis="y", labelleft=False, length=0)
axb2.set_xlabel("recall vs Puram 2017"); axb2.set_xlim(-0.04, 1.28)
axb2.set_xticks([0, 0.5, 1.0])
axb2.grid(axis="x"); axb2.set_axisbelow(True); S.despine(axb2)
print("  b: Puram ref cells", pu.puram_ref_cells.fillna(0).astype(int).to_dict())

# ============================ (e) the known HPV+ tumour microenvironment ===
# Uses no annotation machinery: author-reported HPV status is sample metadata.
# Per tumour sample, the % of cells in each compartment; the two dots
# are the medians over HPV+ and HPV- samples. Tumour tissue only, atlas
# scope. Mann-Whitney per compartment, BH over nine. "k/6 studies" counts,
# among the six studies carrying >= 3 tumours of each status, those whose
# within-study medians shift in the same direction as the pooled shift.
gsc = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 8:], width_ratios=[0.30, 1.0],
                              wspace=0.0)
axc = fig.add_subplot(gsc[0, 1])
X_EP = fig.add_subplot(gsc[0, 0]).get_position().x0; fig.delaxes(fig.axes[-1])
letter_at(axc, "e", X_EP)
_ct = pd.crosstab(obs.sample_id.astype(str), obs.compartment.astype(str))
_pr = _ct.div(_ct.sum(axis=1), axis=0) * 100; _pr.columns = _pr.columns.astype(str)
_pr = (_pr.reset_index()
          .merge(meta[["sample_id", "tissue_category", "hpv_status"]], on="sample_id")
          .merge(obs.drop_duplicates("sample_id")[["sample_id", "study"]].astype(str),
                 on="sample_id"))
# tumour tissue = the "Tumor Tissue" level (lymph-node metastases are their own level and are
# excluded from a composition test)
tum = _pr[(_pr.tissue_category == "Tumor Tissue") & _pr.hpv_status.isin(["Positive", "Negative"])]
NPOS, NNEG = int((tum.hpv_status == "Positive").sum()), int((tum.hpv_status == "Negative").sum())
both = [s for s, g in tum.groupby("study")
        if (g.hpv_status == "Positive").sum() >= 3 and (g.hpv_status == "Negative").sum() >= 3]
rows = []
for c in LIN:
    a = tum.loc[tum.hpv_status == "Positive", c]; b = tum.loc[tum.hpv_status == "Negative", c]
    d = np.sign(np.median(a) - np.median(b))
    rep = sum(np.sign(np.median(g.loc[g.hpv_status == "Positive", c])
                      - np.median(g.loc[g.hpv_status == "Negative", c])) == d
              for _, g in tum[tum.study.isin(both)].groupby("study"))
    rows.append((c, float(np.median(a)), float(np.median(b)),
                 float(mannwhitneyu(a, b).pvalue), int(rep)))
eff = pd.DataFrame(rows, columns=["comp", "pos", "neg", "p", "rep"])
_o = np.argsort(eff.p.values); _q = np.empty(len(eff))
_q[_o] = np.minimum.accumulate((eff.p.values[_o] * len(eff) / np.arange(1, len(eff) + 1))[::-1])[::-1]
eff["q"] = np.minimum(_q, 1.0)
eff["l2"] = np.log2((eff.pos + 1e-2) / (eff.neg + 1e-2))
eff = eff.sort_values("l2", ascending=False).reset_index(drop=True)
# Pinned values: group sizes and, for the four compartments with q < 0.05, the medians (1 dp),
# the BH q (1 significant digit) and how many of the six eligible studies shift the same way.
# Update this assert if the inputs change.
_EXPECTED = {"B_cell": ("12.4", "4.7", "1e-04", 5), "Myeloid": ("5.1", "12.0", "2e-06", 4),
        "Fibroblast": ("1.5", "3.0", "4e-02", 3), "Epithelial": ("11.9", "3.5", "4e-02", 2)}
_got = {r.comp: (f"{r.pos:.1f}", f"{r.neg:.1f}", f"{r.q:.0e}", r.rep) for r in eff.itertuples() if r.q < 0.05}
assert (NPOS, NNEG) == (74, 105) and len(both) == 6 and _got == _EXPECTED, \
    ("Fig 5e differs from the numbers asserted here", S.META_DIR, NPOS, NNEG, len(both), _got)
FLOORC = 0.02
yy = np.arange(len(eff))[::-1]
for y, r in zip(yy, eff.itertuples()):
    sig = r.q < 0.05
    p_, n_ = max(r.pos, FLOORC), max(r.neg, FLOORC)
    axc.plot([n_, p_], [y, y], color=S.INK_300 if not sig else S.RULE,
             lw=1.6 if sig else 1.0, zorder=1, solid_capstyle="round")
    axc.scatter([n_], [y], s=22, color=S.BLUE, zorder=3, edgecolors="white", linewidths=0.4)
    axc.scatter([p_], [y], s=22, color=S.VERM, zorder=4, edgecolors="white", linewidths=0.4)
    if sig:
        # beside the pair, clear of d's labels
        _m, _e = f"{r.q:.0e}".split("e")
        _sup = str(int(_e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
        axc.text(max(p_, n_) * 1.7, y, f"q {_m}×10{_sup}; {r.rep}/{len(both)}",
                 fontsize=4.0, va="center", ha="left", color=S.INK)
axc.set_yticks(yy); axc.set_yticklabels([nice(c) for c in eff.comp], fontsize=4.6)
axc.set_xscale("log"); axc.set_xlim(FLOORC * 0.8, 400)
axc.set_xticks([0.1, 1, 10]); axc.set_xticklabels(["0.1", "1", "10"])
# loc="right": the label is wider than this axes and the slot is the last one in the row,
# so it grows leftwards into the (empty) label column instead of clipping at the figure edge
axc.set_xlabel("median % of cells per tumour sample (log)", loc="right")
axc.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.6, color=S.VERM,
                           label=f"HPV+ ({NPOS})"),
                    Line2D([], [], marker="o", ls="", ms=3.6, color=S.BLUE,
                           label=f"HPV− ({NNEG})")],
           loc="upper left", bbox_to_anchor=(-0.01, 1.02), fontsize=4.2,
           handletextpad=0.3, borderpad=0.2, labelspacing=0.3, frameon=False)
axc.grid(axis="x"); axc.set_axisbelow(True); S.despine(axc)
print(f"  e (dumbbell): {NPOS} HPV+ / {NNEG} HPV- tumour samples; within-study {both}")
print(eff.to_string())

# =============================================================== (d) Numbat ====
# The 12-sample table is built from numbat_out/*.cnv.h5ad obs (extract_cnv_cells.py;
# validation/stats/cnv_per_cell.csv holds one sample at a time). "malignant"
# is DEFINED as aneuploid epithelium and "normal epithelial" as diploid, so
# those rows are 100 / 0 % by construction (shaded); the information is the
# aneuploid rate Numbat assigns to every OTHER class.
gsd = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 4:8], width_ratios=[0.42, 1.0],
                              wspace=0.0)
axd = fig.add_subplot(gsd[0, 1])
X_D = fig.add_subplot(gsd[0, 0]).get_position().x0; fig.delaxes(fig.axes[-1])
letter_at(axd, "d", X_D)
cnv = pd.read_parquet(C / "cnv_cells_12.parquet")
cnv["call"] = cnv.malignant_call.astype(str)
ORD_D = ["malignant", "normal_epithelial"] + LIN[:5] + ["Fibroblast", "Endothelial", "Pericyte", "Unresolved"]
ORD_D = [c for c in ORD_D if c in set(cnv.call)]
tot = cnv.groupby("call").size(); an = cnv[cnv.cnv_aneuploid.astype(bool)].groupby("call").size()
pct = (an.reindex(ORD_D).fillna(0) / tot.reindex(ORD_D) * 100)
per_s = (cnv.groupby(["call", "sample_id"]).cnv_aneuploid.agg(["mean", "size"]).reset_index())
per_s = per_s[per_s["size"] >= 50]
yy = np.arange(len(ORD_D))[::-1]
_rng = np.random.default_rng(1)
for y, c in zip(yy, ORD_D):
    defn = c in ("malignant", "normal_epithelial")
    ps = per_s[per_s.call == c]
    if not defn:
        axd.scatter(ps["mean"] * 100, np.full(len(ps), y) + _rng.uniform(-0.12, 0.12, len(ps)),
                    s=6, color=S.INK_300, zorder=2, linewidths=0)
    axd.scatter([pct[c]], [y], s=26, zorder=4, edgecolors="white", linewidths=0.5,
                color=(S.VERM if c == "malignant" else S.light(S.BLUE, 0.25) if defn else col_of(c)))
    axd.text(107, y, f"{pct[c]:.1f} %", fontsize=4.0, va="center", ha="left",
             color=S.INK_SOFT if defn else S.INK)
axd.axhspan(yy[1] - 0.5, yy[0] + 0.5, color=S.INK_100, zorder=0, lw=0)
axd.set_yticks(yy)
axd.set_yticklabels([(nice(c) if c != "normal_epithelial" else "normal epithelial")
                     + f"  ({int(tot[c]):,})" for c in ORD_D], fontsize=4.2)
axd.set_xlim(-2, 132); axd.set_xticks([0, 25, 50, 75, 100])
axd.set_xlabel("% of cells called aneuploid")
axd.grid(axis="x"); axd.set_axisbelow(True); S.despine(axd)
print(f"  d: {cnv.sample_id.nunique()} samples, {len(cnv):,} cells")

# ======================================= (c) viral load, malignant vs normal ===
# Complementary ECDF, zeros included: P(UMIs >= k). The carriage fraction is
# the value at k = 1, the shipped infection flag (>= 2 UMI) the value at k = 2.
gse = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, :4], width_ratios=[0.22, 1.0, 0.09],
                              wspace=0.0)      # 3rd column = gap before d's long row labels
axe = fig.add_subplot(gse[0, 1])
letter_at(axe, "c", X_A)
hv = pd.read_parquet(V3S / "hpv_percell_obs.parquet")
assert len(hv) == len(obs)
# row alignment is by position, so check it on the sample column rather than on the length alone
assert (hv.sample_id.astype(str).values == obs.sample_id.astype(str).values).all(), \
    "hpv_percell_obs.parquet is not row-aligned with cache/obs.parquet"
_obs = obs.reset_index(drop=True)
_obs["viral"] = hv.hpv_umi_percell.values.astype(float)
_obs["inf"] = hv.hpv_cell_infected.values.astype(bool)
ks = np.unique(np.concatenate([[1, 2], np.geomspace(1, 3000, 60).round()])).astype(int)
for k_, lab, col, tx, ty, ha_ in (("malignant", "malignant", S.VERM, 1.12, 0.42, "left"),
                                  ("normal_epithelial", "normal epithelial", S.BLUE, 1.1, 0.0125, "left")):
    v = _obs.loc[_obs.malignant_call.astype(str) == k_, "viral"].values
    fr = np.array([(v >= k).mean() for k in ks]); fr = np.where(fr > 0, fr, np.nan)
    axe.plot(ks, fr, color=col, lw=1.1, drawstyle="steps-post", zorder=3)
    f1, f2 = (v >= 1).mean(), (v >= 2).mean()
    # malignant label sits top-left above its curve; the normal-epithelial label sits in the
    # empty lower-right, right-aligned, level with the blue curve's tail, so it is nearest its
    # own curve. It is wrapped to short lines (one word per line) so it fits between the left
    # axis and the orange curve.
    _nm = f"normal\nepithelial\n({len(v):,})" if k_ == "normal_epithelial" else f"{lab} ({len(v):,})"
    _sc = f"{f1:.1%} ≥ 1;\n{f2:.2%} ≥ 2" if k_ == "normal_epithelial" else f"{f1:.1%} ≥ 1; {f2:.2%} ≥ 2"
    axe.text(tx, ty, f"{_nm}\n{_sc}",
             fontsize=4.2, color=col, va="bottom", ha=ha_, linespacing=1.15, zorder=5,
             path_effects=[pe.withStroke(linewidth=1.0, foreground="white")]
             if k_ == "normal_epithelial" else None)
    print(f"  c (ECDF): {lab} n={len(v):,} >=1 {f1:.4f} >=2 {f2:.4f} shipped-inf "
          f"{_obs.loc[_obs.malignant_call.astype(str) == k_, 'inf'].mean():.4f}")
axe.axvline(2, color=S.INK_300, lw=0.6, ls=(0, (2, 2)), zorder=1)
axe.text(2.15, 1.7e-4, "≥ 2 UMI", fontsize=4.0, color=S.INK_SOFT, va="bottom", ha="left")
axe.set_xscale("log"); axe.set_yscale("log")
axe.set_xlim(1, 3000); axe.set_ylim(1.5e-4, 1.0)
axe.set_xlabel("k, viral UMIs per cell")
axe.set_ylabel("P(UMIs ≥ k)")
axe.grid(); axe.set_axisbelow(True); S.despine(axe)

import page_fit
page_fit.fit_width(fig)     # saved page exactly 183 mm (Nature double column), centred on the ink
print("writing", S.save(fig, str(OUT / "Figure5_validation")))
