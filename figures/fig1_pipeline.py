#!/usr/bin/env python
# FIGURE 1: pipeline and measurement design -> Figure1_pipeline.{pdf,svg,png}
"""Figure 1 -- Pipeline and measurement design. 7 panels, Nature double column.

(Output: Figure1_pipeline.{pdf,svg,png}; fig2_resource.py draws Figure 2.)

a  funnel      pipeline stages (artwork) and the sample funnel 505 -> 388 -> 310,
               losses partitioned by rule (scope, atlas scope, cell floor)
b  strip       the barcode check of the 128 libraries dropped by PREPARE:
               101 bulk / non-10x vs 27 recovered 10x, threshold 0.15 in the gap
c  violins     reads per cell (Cell Ranger) for the 310 atlas samples by 10x kit
               (3' v2, 3' v3, 5'), one dot per sample
d  matrix      the eight HPV types of the hybrid reference: pairwise nucleotide
               identity from global alignment (genome below, L1 ORF above), clustered
e  dots + CI   HPV detection sensitivity in author-reported HPV+ samples by depth
               and by saturation, Wilson 95 % intervals
f  cascade     cells removed per downstream step, 1,971,496 -> 1,586,161
               (CellBender leaves the barcode count unchanged, so it has no row)
g  rank curve  per-sample doublet rate (Scrublet), the 310 atlas samples

Layout: four rows, two half-width columns below the pipeline (a), so the letters
read left to right, top to bottom in the order the text cites them:
a (full width) / b | c / d | e / f | g.

No prose on panels.

Per-sample metadata comes ONLY from the release metadata tables in S.META_DIR
($HNSCOPE_RELEASE_DIR/metadata, or $HNSCOPE_METADATA_DIR), joined on
sample_id; the atlas .h5ad / obs.parquet metadata columns are not read. The HPV-sensitivity tables of panel e are the
validation statistics (S.stats_dir()). Environment: HNSCOPE_RELEASE_DIR, HNSCOPE_INPUTS_DIR, HNSCOPE_CACHE_DIR, HNSCOPE_OUT_DIR (hnscope_style.py; README.md, section 'Figures'), HNSCOPE_DRAFT=1 (PNG only).
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import (Rectangle, FancyBboxPatch,
                                FancyArrowPatch, PathPatch, Polygon)
from matplotlib.path import Path as MPath

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

OUT = S.out_dir()
CACHE = S.cache_dir()
S.use_style()


def load_stage(stage, pattern):
    """Per-sample metric/value summaries of one downstream stage -> one row per sample."""
    rows = {}
    for f in glob.glob(str(S.stage_dir(stage) / pattern)):
        sid = Path(f).stem.split("__")[-1]
        d = pd.read_csv(f)
        rows[sid] = dict(zip(d.metric, d.value))
    return pd.DataFrame(rows).T


qc = load_stage("01_qc", "stats/qc_aggregate_summary__*.csv")
db = load_stage("03_doublets", "stats/doublet_aggregate_summary__*.csv")
print(f"QC {qc.shape}  doublets {db.shape}")

# Height fits the content; surplus stays at the bottom of the page.
H_MM = 241.0
fig = plt.figure(figsize=(S.W2, H_MM * S.MM))


def fy(mm):
    """Figure-y fraction of a position `mm` below the top edge of the page."""
    return 1.0 - mm / H_MM


# Rows, in mm from the top of the page. Every panel below panel a is placed with add_axes
# from these rows and the two column spans, because the left and right panels of
# a row have different label widths and one GridSpec cannot serve both.
ROW_A = (4.72, 62.54)
ROW_BC = (73.2, 108.2)      # b barcode strip | c reads per cell
ROW_DE = (126.2, 174.6)     # d HPV identity matrix | e detection sensitivity
ROW_FG = (195.0, 230.0)     # f cell attrition | g doublet curve
X_L = 0.012                 # figure-x of every left-column letter on this page
X_R = 0.515                 # figure-x of every right-column letter
COL_R = (0.60, 0.975)       # right-column axes span (figure-x)


def ax_at(x0, x1, row, **kw):
    """Axes spanning figure-x [x0, x1] and the mm-from-top interval `row`."""
    return fig.add_axes([x0, fy(row[1]), x1 - x0, fy(row[0]) - fy(row[1])], **kw)


def dy_for(row):
    """Panel-letter dy (axes fraction) that puts the letter 4.2 mm above the axes."""
    return 1.0 + 4.2 / (row[1] - row[0])


gs0 = GridSpec(1, 6, figure=fig, wspace=0.78,
               left=0.075, right=0.975, top=fy(ROW_A[0]), bottom=fy(ROW_A[1]))

# ================== (a) the pipeline and where samples left it ================
# A horizontal funnel whose RIBBON HEIGHT is the sample count, with the losses peeling
# off beneath the stage that caused them; the stage strip sits directly above the
# segment it applies to.
axa = fig.add_subplot(gs0[0, :])
_pa = axa.get_position()
S.panel_label(axa, "a", dx=(X_L - _pa.x0) / _pa.width, dy=1.06)
axa.set_xlim(0, 100); axa.set_ylim(-20, 50.2); axa.axis("off")

proc = pd.read_csv(S.input_file("code_inputs/figure_inputs/sample_processing_summary.tsv"), sep="\t")
meta2 = pd.read_csv(S.META_DIR / "metadata.tsv", sep="\t")
# These columns are read from the release metadata tables; stop if they are absent.
_need = {"chemistry_kit", "library_is_gex", "donor_id", "hpv_status"}
assert _need <= set(meta2.columns), (
    f"{S.META_DIR}/metadata.tsv is not a release metadata table (missing "
    f"{sorted(_need - set(meta2.columns))}); point HNSCOPE_RELEASE_DIR at the "
    "deposited release or HNSCOPE_METADATA_DIR at the metadata tables")
print(f"metadata: {(S.META_DIR / 'metadata.tsv').resolve()} ({len(meta2)} samples)")
_obs = pd.read_parquet(CACHE / "obs.parquet", columns=["sample_id"])
atlas_ids = set(_obs.sample_id.astype(str).unique())
assert atlas_ids <= set(meta2.sample_id.astype(str)), \
    f"atlas samples missing from metadata.tsv: {sorted(atlas_ids - set(meta2.sample_id.astype(str)))[:5]}"
n_all = len(proc)
n_sra = int((~proc.sample_id.astype(str).str.startswith("HRX")).sum())
n_gsa = int(proc.sample_id.astype(str).str.startswith("HRX").sum())
n_ok = int((proc.status == "cr_success").sum())
n_resc = int(((proc.barcode_class.astype(str) == "10x")
              & (proc.status == "cr_success")).sum())
n_non10x = int((proc.status == "non_10x").sum())
n_vdj = int((proc.status == "feature_vdj").sum())
n_multi = int((proc.status == "multi_run").sum())
n_atlas = int(meta2.sample_id.astype(str).isin(atlas_ids).sum())

# -- pipeline stages: author-supplied chevron artwork, labelled --------------
# The artwork (code_inputs/figure_inputs/pipeline_steps.png) is cropped to the chevron band (its baked
# caption is dropped so the hybrid reference can be drawn where this code puts it) and placed as an image.
# Chevron centres were measured off the artwork by classifying each column to
# the nearest stage colour, not guessed, so the labels sit under their own step.
import matplotlib.image as mpimg

strip = mpimg.imread(S.input_file("code_inputs/figure_inputs/pipeline_steps.png"))
SX0, SX1, SY0, SY1 = 0.0, 100.0, 36.0, 48.9
axa.imshow(strip, extent=(SX0, SX1, SY0, SY1), aspect="auto", zorder=3,
           interpolation="bilinear")

# (label, centre as a fraction of the artwork's width, colour)
STAGE_LAB = [("Data\nacquisition",           0.146, S.INK_400),
             ("Read QC &\ndemultiplexing",   0.336, S.IMMUNE[3]),
             ("Alignment &\nquantification", 0.482, S.IMMUNE[2]),
             ("Viral\nquantification",       0.644, S.VERM),
             ("Cell QC &\ndecontamination",  0.785, S.IMMUNE[1]),
             ("Integration &\nannotation",   0.923, S.TEAL)]
for name, fx, col in STAGE_LAB:
    axa.text(SX0 + fx * (SX1 - SX0), SY0 - 1.0, name, ha="center", va="top",
             fontsize=4.2, color=col, fontweight="bold", linespacing=1.2,
             zorder=5)

C_IN, C_HOST2, C_OUT = S.INK_400, S.IMMUNE[2], S.TEAL

# the hybrid reference, drawn under the step that uses it
RX0, RY = 38.5, 26.4
axa.add_patch(FancyBboxPatch((RX0, RY), 8.4, 1.8, boxstyle="round,pad=0.10",
                             facecolor=S.INK_300, edgecolor="none", zorder=4))
axa.text(RX0 + 4.2, RY + 0.9, "GRCh38", ha="center", va="center", fontsize=3.5,
         color=S.INK, zorder=5)
for i in range(8):
    axa.add_patch(FancyBboxPatch((RX0 + 9.3 + i * 0.72, RY), 0.32, 1.8,
                                 boxstyle="round,pad=0.05",
                                 facecolor=S.VERM, edgecolor="none", zorder=4))
axa.text(RX0 + 15.4, RY + 0.9, "8 HPV", ha="left", va="center", fontsize=3.5,
         color=S.VERM, zorder=5)
axa.text(RX0, RY - 0.7, "hybrid reference", ha="left", va="top",
         fontsize=3.6, color=S.INK_SOFT, zorder=5)

# -- the funnel: ribbon height IS the sample count ----------------------------
HMAX, MID = 21.0, 8.0
def hh(n):
    return HMAX * n / n_all

SEG = [(0, 28, n_all, C_IN), (34, 78, n_ok, C_HOST2), (82, 100, n_atlas, C_OUT)]
for x0, x1, n, col in SEG:
    h = hh(n)
    axa.add_patch(FancyBboxPatch((x0, MID - h / 2), x1 - x0, h,
                                 boxstyle="round,pad=0.2",
                                 facecolor=S.light(col, 0.42),
                                 edgecolor="none", zorder=3))
for (x0a, x1a, na, ca), (x0b, x1b, nb, cb) in zip(SEG, SEG[1:]):
    ha_, hb = hh(na), hh(nb)
    axa.add_patch(Polygon([(x1a, MID + ha_ / 2), (x0b, MID + hb / 2),
                           (x0b, MID - hb / 2), (x1a, MID - ha_ / 2)],
                          closed=True, facecolor=S.light(cb, 0.66),
                          edgecolor="none", zorder=2))
for x0, x1, n, lab in [(0, 28, n_all, "retrieved"),
                       (34, 78, n_ok, "processed"),
                       (82, 100, n_atlas, "integrated")]:
    axa.text((x0 + x1) / 2, MID, f"{n}", ha="center", va="center",
             fontsize=6.4, color=S.INK, fontweight="bold", zorder=5)
    axa.text((x0 + x1) / 2, MID - hh(n) / 2 - 1.6, lab, ha="center", va="top",
             fontsize=4.4, color=S.INK_SOFT, zorder=5)
axa.text(14, MID + hh(n_all) / 2 + 1.4, f"{n_sra} SRA / ENA, {n_gsa} GSA-Human",
         ha="center", va="bottom", fontsize=4.0, color=S.INK_SOFT)
axa.text(56, MID + hh(n_ok) / 2 + 1.4,
         f"{n_resc} recovered as 10x by the barcode audit", ha="center",
         va="bottom", fontsize=4.0, color=S.VERM)

# -- losses peel off beneath the stage that caused them -----------------------
# The 78 samples that are not in the atlas fall under THREE RULES
# (assets/atlas_samples.txt lists the 310 atlas samples):
#   47 out of scope (28 TCR/V(D)J libraries with no gene-expression matrix +
#      19 sorted, antigen-specific T-cell preparations),
#   30 outside the atlas scope,
#    1 below the 50-cell floor at merge.
# Rules, not studies: no study is named.
_ni = meta2[~meta2.sample_id.astype(str).isin(atlas_ids)]
_tcr = _ni.library_strategy.astype(str) == "OTHER"
n_ni_tcr = int(_tcr.sum())
# the release tables flag libraries that measure no gene expression (library_is_gex,
# itself checked against the SRA library_strategy); the two definitions of a
# TCR / V(D)J library have to agree
assert set(meta2.library_is_gex.astype(str).str.lower()) <= {"true", "false"}, \
    meta2.library_is_gex.unique()
assert (_tcr == (_ni.library_is_gex.astype(str).str.lower() == "false")).all(), \
    sorted(_ni.sample_id[_tcr != (_ni.library_is_gex.astype(str).str.lower() == "false")])
_nonpat = _ni.tissue_category.astype(str).isin(
    ["Benign Polyp", "Pre Cancerous", "Healthy Tonsil"]) | (
    (_ni.tissue_category.astype(str) == "Blood/PBMC") & _ni.hpv_status.isna()
    & (_ni.geo_series.astype(str) == "GSE139324"))
n_ni_nonpat = int((~_tcr & _nonpat).sum())
_nonpat_ids = set(_ni.sample_id.astype(str)[~_tcr & _nonpat])
# the loss block below says "donors": one donor_id per excluded sample, or the label is wrong
assert _ni.donor_id[~_tcr & _nonpat].nunique() == n_ni_nonpat, \
    (_ni.donor_id[~_tcr & _nonpat].nunique(), n_ni_nonpat)
n_ni_floor = 1                                   # one sample below the 50-cell floor at merge
n_ni_sorted = len(_ni) - n_ni_tcr - n_ni_nonpat - n_ni_floor
assert n_ni_tcr + n_ni_sorted + n_ni_nonpat + n_ni_floor == n_ok - n_atlas, \
    (n_ni_tcr, n_ni_sorted, n_ni_nonpat, n_ni_floor, n_ok - n_atlas)
print(f"  a: not integrated {n_ok - n_atlas} = {n_ni_tcr} TCR/VDJ + {n_ni_sorted} sorted T "
      f"+ {n_ni_nonpat} non-patient + {n_ni_floor} floor")

LOSS = [(31, n_non10x + n_vdj + n_multi, "excluded before processing",
         [(n_non10x, "non-10x platform"),
          (n_vdj, "feature barcoding / V(D)J"),
          (n_multi, "multi-run, unresolved")]),
        (76, n_ok - n_atlas, "processed but not integrated",
         [(n_ni_tcr + n_ni_sorted, "out of scope: TCR/V(D)J libraries, sorted T cells"),
          (n_ni_nonpat, "donors without a cancer diagnosis"),
          (n_ni_floor, "below the 50-cell floor")])]
# Every element of a loss block hangs off ONE left edge, BX, the left edge of the tail
# that feeds it. x-units are ~2.3x wider in print than y-units here and the tail has
# only 4 y-units of run, so the block sits under the tail. Columns, all relative to BX:
# a two-column table: numerals right-aligned in one gutter, text left-aligned in
# the next, with the total as simply a larger row of the same table.
#     0.4 -> 1.0  bracket spine + tick
#     2.6         total AND sub-counts, right-aligned (one numeral gutter)
#     3.4         heading AND reasons, left-aligned (one text column)
for x, n, head, items in LOSS:
    BX = x - 2.4
    axa.add_patch(Polygon([(x - 2.4, MID - hh(n_all) / 2),
                           (x + 2.4, MID - hh(n_all) / 2),
                           (BX + 2.8, -6.4), (BX + 0.2, -6.4)], closed=True,
                          facecolor=S.INK_300, edgecolor="none", alpha=0.75,
                          zorder=2))
    # one baseline for both, so the heading sits on the number's line rather
    # than on a second line of its own
    axa.text(BX + 3.4, -8.6, f"{n}", ha="right", va="baseline", fontsize=5.4,
             color=S.INK, fontweight="bold")
    axa.text(BX + 4.2, -8.6, head, ha="left", va="baseline", fontsize=4.3,
             color=S.INK_SOFT)
    # a bracket ties the reasons to the number above them, so the block reads as
    # a breakdown of n rather than three loose lines
    y0, dy = -12.4, 3.0
    y1 = y0 - dy * (len(items) - 1)
    axa.plot([BX + 0.4, BX + 0.4], [y0 + 0.9, y1 - 0.9], color=S.INK_300,
             lw=0.6, zorder=3)
    for k, (cnt, why) in enumerate(items):
        yy_ = y0 - dy * k
        axa.plot([BX + 0.4, BX + 1.0], [yy_, yy_], color=S.INK_300, lw=0.6,
                 zorder=3)
        axa.text(BX + 3.4, yy_, f"{cnt}", ha="right", va="center",
                 fontsize=4.0, color=S.INK, fontweight="bold")
        axa.text(BX + 4.2, yy_, why, ha="left", va="center", fontsize=3.9,
                 color=S.INK_SOFT)

# ====================================================== (b) barcode check =====
# From the barcode check of the dropped libraries (code_inputs/figure_inputs/non10x_samples.tsv). It is the table
# the funnel's "26 recovered" comes from, so a and b agree.
axb = ax_at(0.12, 0.47, ROW_BC)
_pb = axb.get_position()
S.panel_label(axb, "b", dx=(X_L - _pb.x0) / _pb.width, dy=dy_for(ROW_BC))
aud = pd.read_csv(S.input_file("code_inputs/figure_inputs/non10x_samples.tsv"), sep="\t")
aud["cls"] = np.where(aud.classification.astype(str) == "10x", "recovered 10x", "bulk / non-10x")
rng = np.random.default_rng(4)
for y, (cls, col) in enumerate((("bulk / non-10x", S.INK_400), ("recovered 10x", S.DIAG))):
    v = aud.loc[aud.cls == cls, "best_match"].values
    axb.scatter(v, np.full(len(v), y) + rng.uniform(-0.22, 0.22, len(v)), s=9, color=col,
                alpha=0.85, linewidths=0, zorder=3, label=f"{cls} ({len(v)})")
axb.axvline(0.15, color=S.VERM, lw=0.8, ls=(0, (3, 2)), zorder=2)
_nb = aud.cls.value_counts()
axb.set_yticks([0, 1]); axb.set_yticklabels([f"bulk / non-10x ({_nb['bulk / non-10x']})",
                                              f"recovered 10x ({_nb['recovered 10x']})"], fontsize=5)
axb.set_ylim(-0.6, 1.6); axb.set_xlim(-0.02, 1.02)
axb.set_xlabel("best whitelist match fraction (threshold 0.15)")
axb.grid(axis="x"); axb.set_axisbelow(True); S.despine(axb)
print("  b:", aud.cls.value_counts().to_dict(), "min recovered", aud.loc[aud.cls == 'recovered 10x', 'best_match'].min(),
      "max bulk", aud.loc[aud.cls == 'bulk / non-10x', 'best_match'].max())

# ================================================== (f) attrition cascade ==
# Per-step losses on their own scale (a waterfall of running totals from zero
# is five near-identical bars). The stage totals are recomputed here from the
# per-sample stage summaries. The barcode count is unchanged by ambient
# correction (02_ambient_rna.py align_cellbender_to_filtered carries every QC
# barcode through), so it is not a row of the plot. n_amb_removed is still
# computed, asserted == 0 (a rebuild in which ambient removes barcodes fails
# loudly instead of the row silently vanishing), kept in the conservation sum,
# and printed.
axc = ax_at(0.185, 0.47, ROW_FG)
_pc = axc.get_position()
S.panel_label(axc, "f", dx=(X_L - _pc.x0) / _pc.width, dy=dy_for(ROW_FG))
amb = pd.concat([pd.read_csv(f) for f in glob.glob(str(S.stage_dir("02_ambient") / "stats/ambient_per_sample_summary__*.csv"))],
                ignore_index=True).set_index("sample_id")
n_raw = int(qc["cells_before_qc"].sum())
qc_removed = {k: int(qc[k].sum()) for k, _, _ in [("removed_high_mito", 0, 0), ("removed_low_genes", 0, 0),
                                                    ("removed_low_counts", 0, 0), ("removed_high_counts", 0, 0)]}
in_amb = amb.index.astype(str)
not_relaunched = qc.loc[~qc.index.astype(str).isin(in_amb), "cells_after_qc"]
n_drop28 = int(not_relaunched.sum())
n_amb_removed = int((qc.loc[qc.index.astype(str).isin(in_amb), "cells_after_qc"] - amb["n_cells"].reindex(
    qc.index[qc.index.astype(str).isin(in_amb)]).values).sum())
n_dbl = int(db["consensus_doublets_removed"].sum())
stale = [s_ for s_ in db.index.astype(str) if s_ not in atlas_ids]
_stale2 = [s_ for s_ in stale if s_ != "SRX13128913"]
n_stale2 = int(db.loc[_stale2, "cells_after"].sum())
n_floor = int(db.loc["SRX13128913", "cells_after"]) if "SRX13128913" in db.index else 0
# The samples excluded here (never relaunched, or dropped at merge) must be the very
# samples panel a counts as outside the atlas scope, derived from the release
# metadata (tissue_category, hpv_status, geo_series): same set, not just the same number.
# What remains of the QC'd samples outside the atlas is the below-floor sample(s).
_excl = set(not_relaunched.index.astype(str)) | set(_stale2)
assert _excl == _nonpat_ids, (sorted(_excl - _nonpat_ids), sorted(_nonpat_ids - _excl))
assert len(set(qc.index.astype(str)) - atlas_ids - _excl) == n_ni_floor, \
    sorted(set(qc.index.astype(str)) - atlas_ids - _excl)
N_ATLAS_CELLS = 1_586_161
assert n_amb_removed == 0, (
    f"ambient correction removes {n_amb_removed} barcodes: Fig 1f needs an ambient row")
assert n_raw - sum(qc_removed.values()) - n_drop28 - n_amb_removed - n_dbl - n_stale2 - n_floor == N_ATLAS_CELLS, \
    (n_raw, qc_removed, n_drop28, n_amb_removed, n_dbl, n_stale2, n_floor)
print(f"  f: raw {n_raw:,} qc {sum(qc_removed.values()):,} excluded-28 {n_drop28:,} ambient {n_amb_removed} "
      f"doublets {n_dbl:,} excluded-2 {n_stale2:,} floor {n_floor} -> {N_ATLAS_CELLS:,}")
ROWS = [("cell QC", None, None),
        (f"samples excluded ({len(_excl)})", n_drop28 + n_stale2, S.INK_300),
        ("doublets", n_dbl, S.BLUE),
        (f"below 50-cell floor ({n_ni_floor})", n_floor, S.INK_300)]
REASONS = [("removed_high_mito", "high mito"), ("removed_low_genes", "low genes"),
           ("removed_low_counts", "low counts"), ("removed_high_counts", "high counts")]
RCOL = [S.CMAP_COUNT(x) for x in (0.95, 0.70, 0.50, 0.32)]
assert all(v for _, v, _ in ROWS if v is not None), ROWS   # every plotted row is non-zero
yy = np.arange(len(ROWS))[::-1]
for y, (lab, val, col) in zip(yy, ROWS):
    if val is None:
        left = 0.0
        for (key, rlab), rc in zip(REASONS, RCOL):
            v = qc_removed[key]
            axc.barh(y, v, left=left, height=0.62, color=rc, edgecolor="white", linewidth=0.5, label=rlab)
            left += v
        val = int(left)
    else:
        axc.barh(y, val, height=0.62, color=col, edgecolor="white", linewidth=0.5)
    axc.annotate(f"{val:,}  ({val / n_raw * 100:.1f}%)", xy=(val, y), xytext=(4, 0),
                 textcoords="offset points", va="center", fontsize=4.6, color=S.INK)
axc.set_yticks(yy); axc.set_yticklabels([r[0] for r in ROWS], fontsize=5.0)
axc.set_xlabel("cells removed"); axc.set_xlim(0, max([v for _, v, _ in ROWS if v] + [sum(qc_removed.values())]) * 1.32)
axc.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, p: f"{v / 1000:.0f}k"))
axc.grid(axis="x"); axc.set_axisbelow(True); S.despine(axc)
axc.legend(loc="lower right", ncol=2, fontsize=4.3, handlelength=0.9, handletextpad=0.3,
           columnspacing=0.7, labelspacing=0.25, frameon=False)

# ============================================ (g) doublet rate, 310 samples ==
axd = ax_at(*COL_R, ROW_FG)
_pd = axd.get_position()
S.panel_label(axd, "g", dx=(X_R - _pd.x0) / _pd.width, dy=dy_for(ROW_FG))
db310 = db[db.index.astype(str).isin(atlas_ids)]
pct = db310.pct_doublets.dropna().sort_values(ascending=False).values
axd.fill_between(np.arange(len(pct)), pct, color=S.light(S.BLUE, 0.55), lw=0)
axd.plot(np.arange(len(pct)), pct, color=S.BLUE, lw=1.0)
med = float(np.median(pct))
axd.axhline(med, color=S.VERM, lw=0.8, ls=(0, (2.5, 1.5)))
axd.annotate(f"median {med:.2f}%", xy=(len(pct) * 0.55, med), xytext=(0, 3),
             textcoords="offset points", fontsize=4.7, color=S.VERM)
n_hi = int((pct > 5).sum())
axd.annotate(f"{n_hi} samples > 5%", xy=(n_hi, pct[n_hi - 1] if n_hi else 0), xytext=(18, -2),
             textcoords="offset points", fontsize=4.5, color=S.INK_SOFT,
             arrowprops=dict(arrowstyle="-", lw=0.5, color=S.INK_SOFT))
axd.set_xlabel(f"sample rank (n = {len(pct)})"); axd.set_ylabel("doublets removed (%)")
axd.set_xlim(0, len(pct)); axd.set_ylim(0, None)
axd.grid(axis="y"); axd.set_axisbelow(True); S.despine(axd)
print(f"  g: n={len(pct)} median {med:.3f} >5%: {n_hi}")

# ===================================== (e) HPV detection sensitivity, with CIs ==
# Step lines implied continuity between unordered bins; dots with Wilson 95 %
# intervals show what the bins can and cannot distinguish.
#
# The bins are a pre-built artifact: validation/v3_chemistry.py joins the atlas
# measurements (viral UMIs, saturation, genes per cell) to the author-reported HPV label
# of the release master and writes the tables read below. A table built from a stale
# label snapshot looks exactly like a current one, so this panel checks the tables
# against the metadata it was given: the clinically-positive samples they were built on
# have to be exactly the author-positive atlas samples of metadata.tsv (the same
# samples, not only the same number), and every bin has to add up to them.
# Location: S.stats_dir() (the validation statistics, built on the release labels).
V3S = S.stats_dir()
_ps = pd.read_csv(V3S / "v3_chemistry_per_sample.tsv", sep="\t")
assert set(_ps.sample_id.astype(str)) == atlas_ids, \
    (len(_ps), len(atlas_ids), sorted(set(_ps.sample_id.astype(str)) ^ atlas_ids)[:5])
_pos_meta = set(meta2.sample_id.astype(str)[(meta2.hpv_status == "Positive")
                                            & meta2.sample_id.astype(str).isin(atlas_ids)])
_pos_tab = set(_ps.sample_id.astype(str)[_ps.hpv_status == "Positive"])
assert _pos_tab == _pos_meta, (
    f"{V3S} was built on other HPV labels than {S.META_DIR}/metadata.tsv: "
    f"only in tables {sorted(_pos_tab - _pos_meta)}, only in metadata {sorted(_pos_meta - _pos_tab)}; "
    "rerun validation/v3_chemistry.py")
n_pos_e = len(_pos_meta)
n_det_e = int(_ps.hpv_detected[_ps.hpv_status == "Positive"].sum())
print(f"  e: {n_det_e} of {n_pos_e} author-reported HPV-positive atlas samples detected "
      f"({100 * n_det_e / n_pos_e:.1f}%)")
def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0, c - h), min(1, c + h))
gse = GridSpec(1, 2, figure=fig, wspace=0.10, left=COL_R[0], right=COL_R[1],
               top=fy(ROW_DE[0]), bottom=fy(ROW_DE[1]))
BIN = {"<500": "<500", "500-1k": "500–1,000", "1k-1.5k": "1,000–1,500", "1.5k-2k": "1,500–2,000", ">2k": ">2,000",
       "30-50": "30–50", "50-70": "50–70", "70-85": "70–85", "85-100": "85–100"}
for j, (path, xcol, xlabel) in enumerate((("v3_chemistry_by_depth.tsv", "median_n_genes", "median genes per cell"),
                                         ("v3_chemistry_by_saturation.tsv", "saturation", "sequencing saturation (%)"))):
    ax = fig.add_subplot(gse[0, j])
    if j == 0:
        _pe = ax.get_position()
        S.panel_label(ax, "e", dx=(X_R - _pe.x0) / _pe.width, dy=dy_for(ROW_DE))
    d = pd.read_csv(V3S / path, sep="\t")
    assert int(d.n_clinical_pos.sum()) == n_pos_e and int(d.n_hpv_detected.sum()) == n_det_e, \
        (path, int(d.n_clinical_pos.sum()), n_pos_e, int(d.n_hpv_detected.sum()), n_det_e)
    print(f"  e: {path}: " + ", ".join(f"{v} {k}/{n}" for v, k, n in
                                       zip(d[xcol], d.n_hpv_detected, d.n_clinical_pos)))
    xs = np.arange(len(d))
    for x, r in zip(xs, d.itertuples()):
        p, lo, hi = wilson(int(r.n_hpv_detected), int(r.n_clinical_pos))
        ax.plot([x, x], [lo, hi], color=S.DIAG, lw=0.9, zorder=2, solid_capstyle="round")
        ax.scatter([x], [p], s=18, color=S.DIAG, zorder=4, edgecolors="white", linewidths=0.4)
        ax.annotate(f"{r.n_hpv_detected}/{r.n_clinical_pos}", xy=(x, hi), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=4.2, color=S.INK_SOFT)
    ax.set_xticks(xs); ax.set_xticklabels([BIN.get(str(v), str(v)) for v in d[xcol]], fontsize=4.2,
                                          rotation=25, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(d) - 0.4); ax.set_ylim(0, 1.18); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(xlabel)
    if j == 0:
        ax.set_ylabel("detection sensitivity")
    else:
        ax.tick_params(axis="y", labelleft=False)
    ax.grid(axis="y"); ax.set_axisbelow(True); S.despine(ax)

LEN = {}
for line in open(S.input_file("code_inputs/figure_inputs/genome.fa.fai")):
    c, l = line.split("\t")[:2]
    if c.startswith("chrHPV"):
        LEN[c.replace("chr", "")] = int(l)

# ============================== (d) the eight HPV types, sequence identity ==
# Papillomavirus gene order is conserved; what keeps the eight TYPES apart is
# sequence identity, not gene order. Identity comes from
# global pairwise alignment (compute_hpv_identity.py: Needleman-Wunsch, EMBOSS
# needle scoring, identical columns / alignment length). Below the diagonal
# the whole genome; above it the L1 ORF, the region papillomavirus taxonomy
# uses to define a type (>10 % L1 divergence = a different type). Rows are
# clustered on genome identity; the alpha-9 types (16, 31, 33, 35, 52, 58) and
# the alpha-7 pair (18, 45) fall out as the two blocks.
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
# the matrix is square (aspect equal), so it is height-limited; anchored at the left
# of its box so the tick labels clear the page edge and the colourbar stays inside
# the left half
axf = ax_at(0.135, 0.45, ROW_DE)
axf.set_anchor("W")
_pi = pd.read_csv(CACHE / "hpv_pairwise_identity.csv")
_types = sorted(set(_pi.a) | set(_pi.b))
G = pd.DataFrame(100.0, index=_types, columns=_types)
L1M = pd.DataFrame(100.0, index=_types, columns=_types)
for r in _pi.itertuples():
    G.loc[r.a, r.b] = G.loc[r.b, r.a] = r.genome_identity * 100
    L1M.loc[r.a, r.b] = L1M.loc[r.b, r.a] = r.L1_identity * 100
_ord = leaves_list(linkage(squareform(100 - G.values, checks=False), method="average"))
_names = [_types[i] for i in _ord]
G = G.loc[_names, _names]; L1M = L1M.loc[_names, _names]
n = len(_names)
A = np.full((n, n), np.nan)
for i in range(n):
    for j in range(n):
        if i > j:
            A[i, j] = G.values[i, j]        # whole genome, below the diagonal
        elif i < j:
            A[i, j] = L1M.values[i, j]      # L1 ORF, above
_cm = S.CMAP_VIRAL.copy(); _cm.set_bad("white")
imf = axf.imshow(np.ma.masked_invalid(A), cmap=_cm, vmin=55, vmax=90, aspect="equal")
for i in range(n):
    for j in range(n):
        if i != j:
            axf.text(j, i, f"{A[i, j]:.0f}", ha="center", va="center", fontsize=3.8,
                     color=S.on_color(imf.cmap(imf.norm(A[i, j]))))
for i in range(n):   # the diagonal carries the genome length
    axf.text(i, i, f"{LEN[_names[i]]:,}\nbp", ha="center", va="center", fontsize=3.0, color=S.INK_SOFT, linespacing=1.1)
axf.set_xticks(range(n)); axf.set_xticklabels(_names, rotation=90, fontsize=4.4)
axf.set_yticks(range(n)); axf.set_yticklabels(_names, fontsize=4.4)
axf.tick_params(length=0)
S.despine(axf, keep=())
axf.apply_aspect()          # fix the active (square) position before placing the letter
_pf = axf.get_position()
S.panel_label(axf, "d", dx=(X_L - _pf.x0) / _pf.width, dy=dy_for(ROW_DE))
SPECIES = {"HPV16": "α9", "HPV31": "α9", "HPV33": "α9", "HPV35": "α9", "HPV52": "α9", "HPV58": "α9",
           "HPV18": "α7", "HPV45": "α7"}
for j, nm in enumerate(_names):
    axf.text(j, -0.62, SPECIES[nm], ha="center", va="bottom", fontsize=4.0, color=S.INK_SOFT)
# which triangle is which: two corner tags, the way identity matrices are labelled
axf.text(n - 0.5, -1.30, "above: L1 ORF", ha="right", va="bottom", fontsize=4.0, color=S.INK_SOFT, style="italic")
axf.text(-0.7, n - 0.35, "below: whole genome", ha="right", va="top", fontsize=4.0, color=S.INK_SOFT, style="italic")
cbf = fig.colorbar(imf, cax=axf.inset_axes([1.04, 0.10, 0.04, 0.80]))
cbf.set_label("pairwise nucleotide identity (%)", fontsize=4.4)
cbf.ax.tick_params(labelsize=4.0, length=1.5); cbf.outline.set_linewidth(0.4)
_off = ~np.eye(n, dtype=bool)
print("  d: order", _names, "genome", np.nanmin(np.tril(A, -1)[np.tril(_off, -1)]).round(1), np.nanmax(np.tril(A, -1)[np.tril(_off, -1)]).round(1),
      "L1", np.nanmin(np.triu(A, 1)[np.triu(_off, 1)]).round(1), np.nanmax(np.triu(A, 1)[np.triu(_off, 1)]).round(1))

# ============================= (c) reads per cell by 10x kit, all 310 ===
# Reads per cell are Cell Ranger's read count over its cell count, which covers every
# atlas sample.
# The groups are the 10x KIT of the release metadata (chemistry_kit: the
# chemistry Cell Ranger itself used for the released matrix; SC5P-R2 and SC5P-PE are
# run modes of the one 5' kit). Every atlas sample has to land in a group, so coverage
# is asserted. Vocabulary, labels and colours are hnscope_style's (S.KITS / S.KIT_LAB /
# S.KIT_COL), shared with the kit track of the resource figure (fig2_resource.py).
KIT_LAB, KIT_COL = S.KIT_LAB, S.KIT_COL
axg = ax_at(*COL_R, ROW_BC)
_pg = axg.get_position()
S.panel_label(axg, "c", dx=(X_R - _pg.x0) / _pg.width, dy=dy_for(ROW_BC))
_au = proc[proc.status == "cr_success"][["sample_id", "n_reads", "est_cells"]].copy()
_au = _au[_au.sample_id.astype(str).isin(atlas_ids)]
_au["rpc"] = pd.to_numeric(_au.n_reads, errors="coerce") / pd.to_numeric(_au.est_cells, errors="coerce")
_au = _au.merge(meta2[["sample_id", "chemistry_kit"]], on="sample_id", how="left", validate="one_to_one")
assert set(_au.sample_id.astype(str)) == atlas_ids, \
    (len(_au), len(atlas_ids), sorted(atlas_ids - set(_au.sample_id.astype(str)))[:5])
assert _au.rpc.notna().all(), _au.loc[_au.rpc.isna(), "sample_id"].tolist()
S.require_kits(_au.chemistry_kit, "Fig 1c")
KIT_ORDER = [k for k in S.KITS if (_au.chemistry_kit == k).any()]    # no sample is lost by this
_rng = np.random.default_rng(5)
_pos = {k: len(KIT_ORDER) - 1 - i for i, k in enumerate(KIT_ORDER)}   # 3' v2 on top
_med = {}
for k in KIT_ORDER:
    i = _pos[k]
    v = _au.loc[_au.chemistry_kit == k, "rpc"].values
    lv = np.log10(v)
    parts = axg.violinplot([lv], positions=[i], vert=False, widths=0.85, showextrema=False)
    for b_ in parts["bodies"]:
        b_.set_facecolor(KIT_COL[k]); b_.set_edgecolor("none"); b_.set_alpha(0.30)
    axg.scatter(lv, i + _rng.uniform(-0.18, 0.18, len(lv)), s=4, color=KIT_COL[k], linewidths=0, zorder=3)
    axg.vlines(np.median(lv), i - 0.30, i + 0.30, color=S.INK, lw=0.9, zorder=4)
    _med[k] = float(np.median(v))
    print(f"  c: {KIT_LAB[k]} n={len(v)} median {_med[k]:,.0f} reads/cell")
axg.set_yticks([_pos[k] for k in KIT_ORDER])
axg.set_yticklabels([f"{KIT_LAB[k]} ({int((_au.chemistry_kit == k).sum())})" for k in KIT_ORDER], fontsize=4.6)
_tk = [4, np.log10(30000), 5, np.log10(300000)]
axg.set_xticks(_tk); axg.set_xticklabels(["10,000", "30,000", "100,000", "300,000"])
axg.set_xlim(np.log10(_au.rpc.min()) - 0.1, np.log10(_au.rpc.max()) + 0.1)
axg.set_ylim(-0.7, len(KIT_ORDER) - 0.3)
axg.set_xlabel("reads per cell (Cell Ranger, log)")
axg.set_ylabel(S.KIT_TERM)
axg.grid(axis="x"); axg.set_axisbelow(True); S.despine(axg)
print(f"  c: n={len(_au)} samples in {len(KIT_ORDER)} kits, range {_au.rpc.min():,.0f}-{_au.rpc.max():,.0f} ({_au.rpc.max()/_au.rpc.min():.1f}x)")
if {"3prime_v2", "3prime_v3"} <= set(_med):
    print(f"  c: median {KIT_LAB['3prime_v2']} / {KIT_LAB['3prime_v3']} = {_med['3prime_v2'] / _med['3prime_v3']:.2f}x "
          f"({_med['3prime_v2']:,.0f} versus {_med['3prime_v3']:,.0f})")

import page_fit
page_fit.fit_width(fig)     # saved page exactly 183 mm (Nature double column), centred on the ink
print("writing", S.save(fig, str(OUT / "Figure1_pipeline")))
