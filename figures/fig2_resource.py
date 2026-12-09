#!/usr/bin/env python
# FIGURE 2: the resource -> Figure2_resource.{pdf,svg,png}
"""Figure 2 -- The resource. 4 panels, Nature double column.

(Output: Figure2_resource.{pdf,svg,png}; fig1_pipeline.py draws Figure 1.)

ALL counts are scoped to the 310-sample released atlas (173 donors, 12
studies). The 388-sample pipeline cohort appears only in Figure 1.

a  site map     primary site x HPV status on a sagittal illustration
b  donut        author-reported HPV status (inner) x specimen type (outer),
                on tissue_category
c  study board  one row per study: HPV, specimen, platform, donors and repeat
                samples, 10x kit (3' v2, 3' v3, 5'), and the completeness of eleven
                author-reported fields (any reported value counts); study colour
                swatches match Figs 3d / 6g / 7a
d  UpSet        which author-reported annotation fields are available TOGETHER

The reads-per-cell distribution (measurement design) is Figure 1c, on Cell Ranger's
reads per cell for all 310 samples. Panels carry no prose.

Per-sample metadata comes ONLY from the release metadata tables in S.META_DIR
($HNSCOPE_RELEASE_DIR/metadata, or $HNSCOPE_METADATA_DIR), joined on
sample_id; the atlas .h5ad / obs.parquet metadata columns are not read. Donors are counted on donor_id only. Environment: HNSCOPE_RELEASE_DIR, HNSCOPE_INPUTS_DIR, HNSCOPE_CACHE_DIR, HNSCOPE_OUT_DIR (hnscope_style.py; README.md, section 'Figures'), HNSCOPE_DRAFT=1 (PNG only).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, Polygon, Wedge, Patch

sys.path.insert(0, str(Path(__file__).parent))
import marsilea as ma
import marsilea.plotter as mp

import hnscope_style as S

R5 = S.release_dir()
OUT = S.out_dir()
CACHE = S.cache_dir()
S.use_style()
S.enable_marsilea()

# --------------------------------------------------------------------- inputs
meta = pd.read_csv(S.META_DIR / "metadata.tsv", sep="\t")
# These columns are read from the release metadata tables; stop if they are absent.
#: the eleven author-reported fields of panels c and d. Each is one column of metadata.tsv (age: its two
#: derived columns age_years and age_group, either of which marks a reported age); sex and hpv_status are
#: the reported labels. A sample counts for a field when the column holds a value.
FIELDS = ["sex", "age", "primary_site", "subsite", "hpv_status", "t_stage", "n_stage", "stage_group",
          "smoking_status", "alcohol_use", "treatment_status"]
COLUMNS = {"age": ("age_years", "age_group")}
_need = ({"chemistry_kit", "donor_id", "hpv_status", "tissue_category"} | set(FIELDS) - set(COLUMNS)
         | {k for ks in COLUMNS.values() for k in ks})
assert _need <= set(meta.columns), (
    f"{S.META_DIR}/metadata.tsv is not a release metadata table (missing "
    f"{sorted(_need - set(meta.columns))}); point HNSCOPE_RELEASE_DIR at the "
    "deposited release or HNSCOPE_METADATA_DIR at the metadata tables")
print(f"metadata: {(S.META_DIR / 'metadata.tsv').resolve()} ({len(meta)} samples)")

# the atlas sample list, read cheaply from the categorical index
import h5py
with h5py.File(R5 / "atlas/final_atlas.h5ad", "r") as f:
    atlas_samples = {s.decode() if isinstance(s, bytes) else str(s)
                     for s in f["obs/sample_id/categories"][:]}

assert atlas_samples <= set(meta.sample_id), sorted(atlas_samples - set(meta.sample_id))[:5]
meta["in_atlas"] = meta.sample_id.isin(atlas_samples)
# EVERY count in this figure is atlas-scoped. The released secondary record is
# the 310-sample atlas, so a reader counting samples, patients or studies here
# must get the same numbers they get from the object they download. The 388-
# sample cohort is a PIPELINE state and belongs only where a pipeline step is
# the subject (Figure 1's provenance and attrition panels).
#   388 -> 310 samples, 13 -> 12 studies, 218 -> 173 donors (donor_id). The counts are printed below.
_n_cohort, _n_cohort_donors = len(meta), meta.donor_id.nunique()
meta = meta[meta.in_atlas].copy()
# donors are counted on donor_id and nothing else, so every atlas sample needs one
assert meta.donor_id.notna().all(), meta.sample_id[meta.donor_id.isna()].tolist()[:5]
print(f"  atlas: {len(meta)} samples of {_n_cohort}, {meta.donor_id.nunique()} donors of "
      f"{_n_cohort_donors} (donor_id), {meta.geo_series.fillna(meta.study_accession).nunique()} studies")
# primary_site carries case variants ('Oral Cavity' / 'Oral cavity'); merge them
meta["site"] = meta.primary_site.str.strip().str.title()
meta["hpv"] = meta.hpv_status.fillna("Unlabelled").replace(
    {"Positive": "Positive", "Negative": "Negative"})
meta["geo"] = meta.geo_series.fillna(meta.study_accession)

order = meta.geo.value_counts().index.tolist()          # studies, most -> least
# study colours follow the entity across figures: S.STUDY is indexed by the
# study's rank in atlas CELL count (Fig 3d's stack order), not by samples
# Cells per sample come from the atlas cache (sample_id only); the study of each
# sample comes from the release table, not from the obs `study` column.
_cells = pd.read_parquet(CACHE / "obs.parquet",
                         columns=["sample_id"]).sample_id.astype(str).value_counts()
_study_of = meta.set_index("sample_id").geo
assert set(_cells.index) == set(_study_of.index), \
    (len(_cells), len(_study_of), sorted(set(_cells.index) ^ set(_study_of.index))[:5])
_obs_study = (_cells.groupby(_study_of.reindex(_cells.index).values).sum()
              .sort_values(ascending=False))
STUDY_COL = {s_: S.STUDY[i] for i, s_ in enumerate(_obs_study.index)}
# Figs 3d / 6g / 7a colour by the obs `study` ranking; the two must be one ranking
_chk = pd.read_parquet(CACHE / "obs.parquet",
                       columns=["study"]).study.astype(str).value_counts()
assert list(_chk.index) == list(_obs_study.index), (list(_chk.index), list(_obs_study.index))
# specimen levels of tissue_category
TIS_NAME = {"Tumor Tissue": "tumour tissue", "Blood/PBMC": "blood / PBMC",
            "Non-Tumor Tissue": "adjacent normal", "Lymph node": "lymph-node metastasis",
            "Pre Cancerous": "pre-malignant"}
TIS_ORDER = ["Tumor Tissue", "Blood/PBMC", "Non-Tumor Tissue", "Lymph node", "Pre Cancerous"]
TCOL = {"Tumor Tissue": S.INK, "Blood/PBMC": S.INK_400, "Non-Tumor Tissue": S.RULE,
        "Lymph node": S.INK_SOFT,
        # pale gold: the other four specimen types are greys and INK_300 is
        # S.ABSENT ("unlabelled" in the HPV ring/track), so pre-malignant needs
        # its own pale hue (not blue/vermilion/teal, which carry meaning here)
        "Pre Cancerous": "#E6D28A"}
meta["tis"] = meta.tissue_category.astype(str)
assert set(meta.tis) <= set(TIS_ORDER), set(meta.tis) - set(TIS_ORDER)


# ------------------------------------------------------------------- canvas
fig = plt.figure(figsize=(S.W2, 170 * S.MM))
# rows: a | b ; c board (full width) ; d UpSet (full width)
ML, MR = 0.052, 0.978
MR_N = 0.843
ROW_A = (0.660, 0.968)
ROW_C = (0.330, 0.615)
ROW_D = (0.018, 0.300)
gsA = GridSpec(1, 2, figure=fig, wspace=0.10, width_ratios=[1.314, 1.433],
               left=ML - 0.018, right=MR_N - 0.006, top=ROW_A[1], bottom=ROW_A[0])
RECT_C = (ML - 0.030, ROW_C[0], MR + 0.008, ROW_C[1])
RECT_D = (ML - 0.018, ROW_D[0] + 0.018, 0.72, ROW_D[1])   # not stretched to the margin

# ================================================== (a) anatomical site map ==
axa = fig.add_subplot(gsA[0, 0])
S.panel_label(axa, "a", dx=-0.030, dy=1.06)
import matplotlib.image as mpimg
img = mpimg.imread(S.input_file("code_inputs/figure_inputs/headneck_tract.png"))
IH, IW = img.shape[0], img.shape[1]
# the illustration is context, the pies are the data: draw it at reduced
# opacity over white so the charts sit in front of it rather than on it
axa.imshow(img, extent=(0, IW, IH, 0), zorder=2, interpolation="bilinear", alpha=0.45)
axa.set_xlim(-0.027 * IW, 1.420 * IW)
axa.set_ylim(1.075 * IH, -0.020 * IH)
axa.set_aspect("equal"); axa.set_anchor("N"); axa.axis("off")
SITES = [("Oral Cavity",              0.385, 0.324, False),
         ("Oral cav. / oropharynx",   0.533, 0.352, True),
         ("Oropharynx",               0.680, 0.388, False),
         ("Hypopharynx",              0.716, 0.600, False),
         ("Larynx",                   0.683, 0.706, False)]
SITES = [(nm, fx * IW, fy * IH, amb) for nm, fx, fy, amb in SITES]
site_col = meta.site.fillna("Unrecorded")
KEY = {"Oral cav. / oropharynx": "Oral Cavity / Oropharynx"}
# every site in the table has a pie on this map: a site that is not one of the five would vanish
_drawn_sites = {KEY.get(nm, nm) for nm, *_ in SITES}
assert set(site_col) - {"Unrecorded"} <= _drawn_sites, sorted(set(site_col) - {"Unrecorded"} - _drawn_sites)
RMAX = 0.0853 * IH
nmax = max(int((site_col == KEY.get(nm, nm)).sum()) for nm, *_ in SITES)
LX = 1.044 * IW
LY = [0.075, 0.278, 0.455, 0.660, 0.860]
for j, (name, cx, cy, amb) in enumerate(SITES):
    sub = meta[site_col == KEY.get(name, name)]
    n = len(sub)
    if n == 0:
        continue
    r = RMAX * (n / nmax) ** 0.5
    axa.add_patch(Wedge((cx, cy), r * 1.13, 0, 360, facecolor="white",
                        edgecolor="none", alpha=0.92, zorder=4))
    theta = 90.0
    _ks = [k for k in ["Positive", "Negative", "Unlabelled"]
           if (sub.hpv == k).sum() > 0]
    _sp = [(sub.hpv == k).sum() / n * 360 for k in _ks]
    for i_, (k, sp_) in enumerate(zip(_ks, _sp)):
        # every normal wedge keeps its white edge; a wedge < 8 deg is drawn
        # last with NO edge (and no stroke width), so it renders at its true
        # angle and its fill covers the inner half of its neighbours' white
        # strokes (an own-colour stroke would widen it by ~1.6 px at 600 dpi)
        _small = sp_ < 8
        axa.add_patch(Wedge((cx, cy), r, theta, theta + sp_,
                            facecolor=S.HPV[k],
                            edgecolor="none" if _small else "white",
                            linewidth=0 if _small else 0.6,
                            zorder=5.5 if _small else 5))
        theta += sp_
    axa.add_patch(Wedge((cx, cy), r, 0, 360, facecolor="none",
                        edgecolor=S.INK, linewidth=0.55, zorder=6,
                        linestyle=(0, (2.2, 1.4)) if amb else "solid"))
    npos = int((sub.hpv == "Positive").sum()); nneg = int((sub.hpv == "Negative").sum())
    nunl = n - npos - nneg
    # counts, not a percentage: a percentage would hide the samples that carry no label
    print(f"  a: {name}: n={n} HPV+ {npos} neg {nneg} unlabelled {nunl}")
    line = f"HPV+ {npos} of {npos + nneg} scored" if (npos + nneg) else "not scored"
    if nunl:
        line += f", {nunl} unlabelled"
    axa.annotate(f"{name}\nn = {n}\n{line}",
                 xy=(cx + r * 0.72, cy), xytext=(LX, LY[j] * IH),
                 ha="left", va="center", fontsize=4.6, color=S.INK,
                 linespacing=1.3, zorder=7,
                 arrowprops=dict(arrowstyle="-", lw=0.4, color=S.INK_SOFT,
                                 shrinkA=0, shrinkB=1))
# size key
kx, kbot = 0.105 * IW, 1.000 * IH
rmax_key = RMAX * (150 / nmax) ** 0.5
for n_key in (150, 50, 10):
    rk = RMAX * (n_key / nmax) ** 0.5
    axa.add_patch(Wedge((kx, kbot - rk), rk, 0, 360, facecolor="none",
                        edgecolor=S.INK_SOFT, linewidth=0.45, zorder=6))
    axa.plot([kx, kx + rmax_key + 0.030 * IW], [kbot - 2 * rk] * 2,
             color=S.GRID, lw=0.35, zorder=5)
    axa.annotate(f"{n_key}", xy=(kx + rmax_key + 0.038 * IW, kbot - 2 * rk),
                 fontsize=4.3, color=S.INK_SOFT, ha="left", va="center")
axa.annotate("samples", xy=(kx, kbot + 0.022 * IH), fontsize=4.4,
             color=S.INK_SOFT, ha="center", va="top")
# ================================================ (b) specimen x HPV, donut ==
# Two rings: OUTER = specimen type (tissue_category), INNER = the author-reported HPV label within each specimen type
# (each HPV arc nests inside its specimen's angular span, same order). Blood and
# lymph node carry the donor's label, not a tumour measurement. Rows come from the
# harmonised category (tissue_category). Specimen labels sit just outside their outer-ring wedge at its
# angular midpoint; only the pre-malignant wedge (< 6 deg) needs a short leader.
axb = fig.add_subplot(gsA[0, 1])
# nudge the whole donut (+ its letter, labels and legend, which are all axes-anchored) 4 mm right
# so the left-hand specimen labels keep >= 8 mm clear of panel a's right-hand site text
_pb = axb.get_position()
axb.set_position([_pb.x0 + 4.0 / 183.0, _pb.y0, _pb.width, _pb.height])
S.panel_label(axb, "b", dx=-0.055, dy=1.06)
counts = meta.tis.value_counts().reindex(TIS_ORDER).dropna()
total_t = int(counts.sum())
R_OUT, W_OUT = 0.98, 0.29                     # outer ring (specimen): 0.98 -> 0.69
R_IN, W_IN = 0.65, 0.30                       # inner ring (HPV):      0.65 -> 0.35 (white gap 0.04)
R_LAB = R_OUT + 0.045                         # label anchor radius, just outside the outer ring
theta = 90.0
_spans = [n_ / total_t * 360 for n_ in counts.values]
# inner ring: HPV arcs nested within each specimen's span (same order and colours as
# the outer ring; the arcs of one specimen sum to that specimen's wedge angle). A wedge < 8 deg
# is drawn last with no edge, so it renders at its true angle (no own-colour stroke,
# hence no dark rim from the stroke overlapping the alpha fill).
_hpv_arcs = []                                # (specimen idx, label, start angle, span)
_t = 90.0
for i_, (name, n) in enumerate(counts.items()):
    sub = meta[meta.tis == name]
    _t2 = _t
    for k in ["Positive", "Negative", "Unlabelled"]:
        if (sub.hpv == k).sum() == 0:
            continue
        sp_ = (sub.hpv == k).sum() / max(len(sub), 1) * _spans[i_]
        _hpv_arcs.append((i_, k, _t2, sp_))
        _t2 -= sp_
    _t -= _spans[i_]
for i_, k, t2, sp_ in _hpv_arcs:
    _small = sp_ < 8
    axb.add_patch(Wedge((0, 0), R_IN, t2 - sp_, t2, width=W_IN,
                        facecolor=S.HPV[k],
                        edgecolor="none" if _small else "white",
                        linewidth=0 if _small else 0.6, alpha=0.92,
                        zorder=2 if _small else 1))
_spec_mid = {}                                # specimen -> wedge midpoint angle (deg)
for i_, (name, n) in enumerate(counts.items()):
    span = _spans[i_]
    axb.add_patch(Wedge((0, 0), R_OUT, theta - span, theta, width=W_OUT,
                        facecolor=TCOL[name],
                        edgecolor="none" if span < 8 else "white",
                        linewidth=0 if span < 8 else 0.8,
                        zorder=2 if span < 8 else 1))
    _spec_mid[name] = theta - span / 2
    theta -= span
for name, n in counts.items():
    mid = np.radians(_spec_mid[name])
    cx, sy = np.cos(mid), np.sin(mid)
    txt = f"{TIS_NAME[name]}\n{int(n)} ({n / total_t * 100:.0f}%)"
    if name == "Pre Cancerous":
        # too narrow for a label on the wedge: one short leader, radially out from the
        # wedge midpoint, then a horizontal run to the label (placed to the upper right,
        # over the free space above the tumour wedge)
        xa, ya = (R_OUT - 0.03) * cx, (R_OUT - 0.03) * sy
        xe, ye = (R_OUT + 0.075) * cx, (R_OUT + 0.075) * sy
        xl = xe + 0.10
        axb.plot([xa, xe, xl], [ya, ye, ye], color=S.INK_SOFT, lw=0.4,
                 solid_capstyle="butt", solid_joinstyle="miter", zorder=8)
        axb.plot([xa], [ya], marker="o", ms=1.5, mfc="white", mec=S.INK_SOFT, mew=0.35, zorder=9)
        axb.annotate(txt, xy=(xl + 0.025, ye), ha="left", va="center",
                     fontsize=4.4, color=S.INK, linespacing=1.25, zorder=8)
    else:
        axb.annotate(txt, xy=(R_LAB * cx, R_LAB * sy),
                     ha="left" if cx > 0.15 else "right",
                     va="bottom" if sy > 0.85 else ("top" if sy < -0.85 else "center"),
                     fontsize=4.4, color=S.INK, linespacing=1.25, zorder=8)
axb.annotate(f"{total_t}\nsamples", xy=(0, 0), ha="center", va="center",
             fontsize=5.4, color=S.INK, fontweight="bold", linespacing=1.2)
axb.set_xlim(-1.62, 1.62); axb.set_ylim(-1.13, 1.13)
axb.set_aspect("equal"); axb.set_anchor("N"); axb.axis("off")
_leg = axb.legend(handles=[Patch(facecolor=S.HPV["Positive"], label="HPV positive"),
                    Patch(facecolor=S.HPV["Negative"], label="HPV negative"),
                    Patch(facecolor=S.HPV["Unlabelled"], edgecolor="white", label="unlabelled")],
           loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=3, fontsize=4.4,
           handlelength=1.0, handletextpad=0.35, columnspacing=0.9, frameon=False,
           title="author-reported HPV (inner ring)", title_fontsize=4.4)
_leg.get_title().set_color(S.INK_SOFT)
print("  b:", counts.astype(int).to_dict())
print("  b: HPV positive / negative / unlabelled within specimen:",
      {n_: [int((meta[meta.tis == n_].hpv == k).sum()) for k in ("Positive", "Negative", "Unlabelled")]
       for n_ in counts.index})

# ================================= (c) one aligned block per study ============
order_b = meta.geo.value_counts().index.tolist()
per = (meta.groupby("geo")
           .agg(samples=("sample_id", "size"), donors=("donor_id", "nunique"))
           .loc[order_b])
print("  c donors per study:", per.donors.to_dict())
CLIN = FIELDS                      # all eleven are required columns (asserted with the inputs)
_BAD = ["nan", "", "none", "na", "unknown", "not reported"]


def _ok(col):
    return col.notna() & ~col.astype(str).str.lower().isin(_BAD)


# ONE convention for all eleven fields: a sample counts for a field when the column has a value, i.e. it is
# present and is not a non-value token (_BAD).


def _present(c):
    """A value is recorded for the field (any of its columns)."""
    return pd.Series(np.logical_or.reduce([_ok(meta[k]).to_numpy() for k in COLUMNS.get(c, (c,))]), index=meta.index)


for _c in CLIN:
    print(f"  c/d: {_c}: reported {int(_present(_c).sum())}")

fillmat = np.vstack([[_present(c)[meta.geo == g].mean() for c in CLIN]
                     for g in order_b])
print("  c completeness (fraction of the study's samples with a value):\n",
      pd.DataFrame(fillmat, index=order_b, columns=CLIN).round(3).to_string())
# 10x KIT (chemistry_kit of the release metadata: the chemistry Cell Ranger itself
# used for each released matrix; SC5P-R2 and SC5P-PE are run modes of the one 5' kit).
# Vocabulary, labels, colours and the name "10x kit" are hnscope_style's (S.KITS /
# S.KIT_LAB / S.KIT_COL / S.KIT_TERM), shared with Figure 1c (fig1_pipeline.py). Every
# atlas sample has to land in a level, so coverage is asserted: a level missing from the
# list would otherwise be dropped silently.
KIT_LAB, KIT_COL = S.KIT_LAB, S.KIT_COL
S.require_kits(meta.chemistry_kit, "Fig 2c")
chem_n = (meta.groupby(["geo", "chemistry_kit"]).size().unstack(fill_value=0)
              .reindex(columns=list(S.KITS), fill_value=0).loc[order_b])
assert (chem_n.sum(axis=1) == per.samples).all(), (chem_n.sum(axis=1) - per.samples).to_dict()
chem = chem_n.div(chem_n.sum(axis=1), axis=0)
chem_items = [k for k in S.KITS if chem_n[k].sum() > 0]      # an empty level has no sample to lose
print(f"  c {S.KIT_TERM} per study:",
      {g: {KIT_LAB[k]: int(chem_n.loc[g, k]) for k in S.KITS if chem_n.loc[g, k]} for g in order_b})
_FS, _FSS = 4.6, 4.0
_LBL = dict(fontsize=_FS, color=S.INK)

subc = S.marsilea_cell(fig, RECT_C, "c", dx=0.002, dy=1.10)
hb = ma.Heatmap(fillmat, cmap=S.CMAP_META, vmin=0, vmax=1,
                width=1.52, height=1.46, label="field completeness\n")   # trailing newline: lifts the title clear of the 1.0 tick label
hb.add_bottom(mp.Labels([c.replace("_", " ") for c in CLIN], fontsize=_FSS, rotation=90))
hb.add_left(mp.StackBar((chem[chem_items].T * 100).values, items=[KIT_LAB[k] for k in chem_items],
                        colors=[KIT_COL[k] for k in chem_items], width=0.70,
                        label=S.KIT_TERM, label_props=_LBL,
                        legend_kws=dict(title=S.KIT_TERM, fontsize=3.6, size=0.42)),
            name="chem", size=.27, pad=.050)
hb.add_left(mp.StackBar(np.vstack([per.donors.values, per.samples.values - per.donors.values]),
                        items=["donors", "repeat samples"],
                        colors=[S.BLUE, S.light(S.BLUE, 0.55)], width=0.70,
                        label="samples", label_props=_LBL,
                        legend_kws=dict(title="samples", fontsize=3.6, size=0.42)),
            name="samples", size=.38, pad=.065)
HPV_ORDER = ["Positive", "Negative", "unlabelled"]
HPV_COL = {"Positive": S.VERM, "Negative": S.BLUE, "unlabelled": S.ABSENT}
hpv_x = (meta.assign(h=meta.hpv_status.fillna("unlabelled"))
             .groupby(["geo", "h"]).size().unstack(fill_value=0).loc[order_b])
assert set(hpv_x.columns) <= set(HPV_ORDER), sorted(set(hpv_x.columns) - set(HPV_ORDER))  # the reindex drops any other label
hpv_x = hpv_x.reindex(columns=HPV_ORDER, fill_value=0)
print("  c HPV positive / negative / unlabelled per study:",
      {g: hpv_x.loc[g].astype(int).tolist() for g in order_b})
hpv_x = hpv_x.div(hpv_x.sum(axis=1), axis=0)
tis_x = (meta.groupby(["geo", "tis"]).size().unstack(fill_value=0).loc[order_b])
tis_x = tis_x.reindex(columns=TIS_ORDER, fill_value=0)
tis_x = tis_x.div(tis_x.sum(axis=1), axis=0)
INSTR_NAME = {"NextSeq 500": "NextSeq 500", "Illumina NovaSeq 6000": "NovaSeq 6000",
              "Illumina HiSeq 4000": "HiSeq 4000", "HiSeq X Ten": "HiSeq X Ten"}
INSTR_COL = {"NextSeq 500": S.IMMUNE[1], "Illumina NovaSeq 6000": S.IMMUNE[0],
             "Illumina HiSeq 4000": S.IMMUNE[3], "HiSeq X Ten": S.IMMUNE[4]}
ins_x = (meta.assign(i=meta.instrument_model.fillna("other"))
             .groupby(["geo", "i"]).size().unstack(fill_value=0).loc[order_b])
# every platform in the atlas has a colour: the filter below would drop any other one, and the
# track would renormalise to 100% without it
assert set(ins_x.columns) <= set(INSTR_COL), sorted(set(ins_x.columns) - set(INSTR_COL))
ins_items = [i for i in INSTR_COL if i in ins_x.columns]
ins_x = ins_x.reindex(columns=ins_items, fill_value=0)
ins_x = ins_x.div(ins_x.sum(axis=1), axis=0)
hb.add_left(mp.StackBar((ins_x.T * 100).values, items=[INSTR_NAME[i] for i in ins_items],
                        colors=[INSTR_COL[i] for i in ins_items], width=0.70,
                        label="platform", label_props=_LBL,
                        legend_kws=dict(title="platform", fontsize=3.6, size=0.42)),
            name="platform", size=.26, pad=.130)   # pad: gap to the next track inward ("samples")
hb.add_left(mp.StackBar((tis_x.T * 100).values, items=[TIS_NAME[t] for t in TIS_ORDER],
                        colors=[TCOL[t] for t in TIS_ORDER], width=0.70,
                        label="specimen", label_props=_LBL,
                        legend_kws=dict(title="specimen", fontsize=3.6, size=0.42)),
            name="specimen", size=.26, pad=.110)   # pad: gap to platform
hb.add_left(mp.StackBar((hpv_x.T * 100).values, items=HPV_ORDER,
                        colors=[HPV_COL[h] for h in HPV_ORDER], width=0.70,
                        label="HPV", label_props=_LBL,
                        legend_kws=dict(title="HPV status", fontsize=3.6, size=0.42)),
            name="hpv", size=.26, pad=.050)
# the study's colour, as it appears in Figs 3d, 6g and 7a
hb.add_left(mp.Colors(list(order_b), palette={g: STUDY_COL[g] for g in order_b},
                      linewidth=0.25, linecolor="white",
                      label=None), size=.05, pad=.02, legend=False)
hb.add_left(mp.Labels(order_b, fontsize=_FS), pad=.04)
hb.add_legends(side="right", stack_size=3, pad=.04, legend_spacing=5, stack_spacing=6)
S.render_in(hb, subc, base=_FS)
# the four 0-100 tracks have adjacent end ticks that would collide; the bars are
# all 100 % wide, so the ticks carry no information.
for _nm in ("hpv", "specimen", "platform", "chem"):
    _ax = hb.get_ax(_nm)
    _ax.set_xticks([])
_axs = hb.get_ax("samples"); _axs.tick_params(labelsize=3.8)
for _ax in subc.axes:
    _p = _ax.get_position()
    if _p.x1 > 0.90:
        _ax.set_position([_p.x0, _p.y0, max(0.90 - _p.x0, 0.01), _p.height])

# ============================ (d) annotation fields available TOGETHER ==========
pres = pd.DataFrame({c.replace("_", " "): _present(c) for c in CLIN})
udata = ma.UpsetData.from_memberships(
    [list(r[r].index) for _, r in pres.iterrows()],
    items_names=meta.sample_id.astype(str).tolist())
subd = S.marsilea_cell(fig, RECT_D, "d", dx=0.002, dy=0.998)
# metadata availability is a property of the annotation, not of a lineage:
# the purple family (as the completeness ramp in c), not blue
us = ma.Upset(udata, min_cardinality=6, sort_subsets="-cardinality",
              color=S.DIAG, shading=0.12, linewidth=0.7, radius=11,
              add_labels="left", add_sets_size="left",
              width=2.9, height=0.80, fontsize=_FS,   # row pitch 1.85 mm
              sets_label_kws=dict(fontsize=4.2),
              intersection_kws=dict(color=S.DIAG, props=dict(fontsize=_FSS)),
              sets_size_kws=dict(color=S.light(S.DIAG, 0.45), props=dict(fontsize=3.6)))
S.render_in(us, subd, base=_FS)
print("  d: set sizes", pres.sum().sort_values(ascending=False).to_dict())
_combo = pres.apply(lambda r: tuple(r[r].index), axis=1).value_counts()
print("  d: intersections >= 6:", [int(v) for v in _combo[_combo >= 6].tolist()],
      "| distinct combinations:", len(_combo),
      "| samples with all", len(CLIN), "fields:", int((pres.sum(axis=1) == len(CLIN)).sum()))
print(f"  d: most frequent combination: {int(_combo.iloc[0])} samples, fields it lacks: "
      f"{[c for c in pres.columns if c not in _combo.index[0]]}")

import page_fit
page_fit.fit_width(fig)     # saved page exactly 183 mm (Nature double column), centred on the ink
print("writing", S.save(fig, str(OUT / "Figure2_resource")))
