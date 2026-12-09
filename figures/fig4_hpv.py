#!/usr/bin/env python
"""Figure 4 -- HPV quantification. 7 panels, Nature double column.

a  strain panel   samples with any viral UMI at TWO scopes (atlas 310 filled,
                 the cohort's 360 gene-expression libraries outline) + UMI mass
                 (log dots); absent strains drawn as explicit zeros.
b  genome circle  HPV16 is a 7,906 bp circular genome: ORF arrows, spliced
                 products, URR, and a log UMI bar per ORF (pyCirclize)
c  rate x load   is the viral signal epithelial-restricted?
d  matrix        author-reported status x measured expression
e  paired plot   within-patient tumour vs non-tumour (the built-in control)
f  gate sweep    sensitivity / specificity vs the viral UMI threshold (279
                 labelled atlas samples); the any-detection gate sits on the
                 sweep, the two cell-level gates in a labelled side column
g  rank plot     per-sample viral UMI, ordered, filled by author-reported status
                 (the cohort's gene-expression libraries; V(D)J / TCR libraries excluded)

Panel letters follow the order the text cites them (a, b | c, d, e | f, g). The
axes variables map to panels as: axc = g, axf = e, axe = d, axg = c, axh/axc2 = f.
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle, FancyArrow

sys.path.insert(0, str(Path(__file__).parent))
import hnscope_style as S

# per-cell viral UMI tables of every cohort library: the *_hpv_quant.csv members of per_sample/*.tar.* (S.hpv_quant_dir() unpacks them
# into the cache directory once); only read when a viral cache below is missing
HQ = None
OUT = S.out_dir()
CACHE = S.cache_dir()
S.use_style()
# The detection-gate sweep, built on the release metadata by validation/v3_concordance.py
# (S.stats_dir()).
V3S = S.stats_dir()

# ------------------------------------------------ aggregate the 389 per-sample
# viral tables once, then cache (67 MB raw -> a few kB of summaries)
def need_quant_tables():
    global HQ
    HQ = S.hpv_quant_dir()


def build_cache():
    need_quant_tables()
    frames = []
    for f in sorted(HQ.glob("*_hpv_quant.csv")):
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        if not len(d):
            continue
        frames.append(d)
    q = pd.concat(frames, ignore_index=True)
    q.groupby("hpv_type", as_index=False).umi_count.sum().to_parquet(CACHE / "strain.parquet")
    (q[q.hpv_type == "HPV16"]
       .groupby("gene_name", as_index=False)
       .agg(umis=("umi_count", "sum"), cells=("cell_barcode", "nunique"),
            samples=("sample_id", "nunique"))
       .to_parquet(CACHE / "hpv16_gene.parquet"))
    percell = q.groupby(["sample_id", "cell_barcode"], as_index=False).umi_count.sum()
    (percell.groupby("sample_id")
            .agg(umis=("umi_count", "sum"),
                 cells_ge1=("umi_count", lambda s: int((s >= 1).sum())),
                 cells_ge2=("umi_count", lambda s: int((s >= 2).sum())))
            .reset_index().to_parquet(CACHE / "persample.parquet"))


if not (CACHE / "persample.parquet").exists():
    need_quant_tables()
    print("building viral cache from", len(list(HQ.glob("*_hpv_quant.csv"))), "files ...")
    build_cache()
if not (CACHE / "persample_strain.parquet").exists():
    need_quant_tables()
    # per sample x strain UMIs (overlap-aware); the quantifier only writes a
    # table for samples with at least one viral read, so absent samples are
    # absent rows, not zero rows
    _fr = []
    for f in sorted(HQ.glob("*_hpv_quant.csv")):
        try:
            _d = pd.read_csv(f)
        except Exception:
            continue
        if len(_d):
            _fr.append(_d.groupby(["sample_id", "hpv_type"], as_index=False)
                          .umi_count.sum())
    pd.concat(_fr, ignore_index=True).to_parquet(CACHE / "persample_strain.parquet")

# Two viral count systems are used; the axis of each panel says which one it is:
#   CONSERVATIVE  Cell Ranger single-assignment, atlas-scoped (310 samples).
#                 -> a (right half: UMI mass), b
#   OVERLAP-AWARE custom quantifier: a read is credited to every overlapping ORF.
#                 Sample-level tables cover the 388-sample cohort; the
#                 concordance table covers 360 of them, and e and g are
#                 restricted to the atlas samples (ATLAS_IDS below):
#                 d = 310 atlas samples, f = their 279 author-labelled ones
#                 (the author-reported positives and negatives; counts are asserted
#                 below), the set v3_concordance_umi_sweep scores.
#                 -> a (left half: detection, at the cohort's 360 gene-expression
#                       libraries AND the atlas scope),
#                    g (the cohort's 360 gene-expression libraries: the 28 V(D)J /
#                       TCR libraries cannot measure expression and are not detections),
#                    e (non-tumour samples + paired tumours),
#                    d (310 atlas samples), f (279 labelled atlas samples),
#                    c (overlap-aware UMIs on the 1.59M ATLAS cells)
atlas_hpv = pd.read_parquet(CACHE / "hpv_gene_atlas.parquet")
strain = (atlas_hpv.groupby("strain", as_index=False).umis.sum()
                   .rename(columns={"strain": "hpv_type", "umis": "umi_count"}))
genes = (atlas_hpv[atlas_hpv.strain == "HPV16"][["orf", "umis"]]
         .rename(columns={"orf": "gene_name"}))
persamp = pd.read_parquet(CACHE / "persample.parquet")

# per-sample labels come from the release tables (S.META_DIR), never from the atlas obs
meta = pd.read_csv(S.META_DIR / "metadata.tsv", sep="\t")
conc = pd.read_csv(S.META_DIR / "hpv_expression_concordance.tsv", sep="\t")
print(f"  release metadata: {S.META_DIR} (sha256: "
      + ", ".join(f"{n} {hashlib.sha256((S.META_DIR / n).read_bytes()).hexdigest()[:12]}"
                  for n in ("metadata.tsv", "hpv_expression_concordance.tsv")) + ")")
# hpv_status_flag is read from the release metadata tables; stop here, with the instruction, if it is absent.
assert "hpv_status_flag" in meta.columns, \
    (f"{S.META_DIR}/metadata.tsv is not the release metadata table (no hpv_status_flag column); "
     "point HNSCOPE_RELEASE_DIR at the deposited release or HNSCOPE_METADATA_DIR at the metadata tables")
# The one atlas sample set (310 = unique sample_id of the released atlas obs).
ATLAS_IDS = set(pd.read_parquet(CACHE / "obs.parquet", columns=["sample_id"])
                .sample_id.astype(str))
# The cohort's gene-expression (GEX) libraries. A V(D)J / TCR library cannot measure gene expression, so its
# viral reads are not an HPV detection: the release marks these libraries library_is_gex = False
# (hpv_concordance = NA_non_gex_library) and the concordance table does not score them. 28 of the 388 cohort
# libraries. The atlas holds gene-expression libraries only.
_gex = meta.library_is_gex.astype(str).str.lower().eq("true")
GEX_IDS = set(meta.sample_id[_gex].astype(str))
N_GEX = len(GEX_IDS)
assert ATLAS_IDS <= GEX_IDS, sorted(ATLAS_IDS - GEX_IDS)[:5]

# ------------------------------------------------------------------- canvas
fig = plt.figure(figsize=(S.W2, 192 * S.MM))
# Three rows, seven panels (reading order a, b | c, d, e | f, g). The three
# operating points of the detection gates sit on the sweep in f, which is computed
# on the same labelled atlas samples as the gates it marks.
# Row 1 is taller: b is a circle, which needs more height than a 1:1 cell of the other rows.
gs = GridSpec(3, 6, figure=fig, height_ratios=[1.30, 1.0, 1.0],
              hspace=0.52, wspace=0.80,
              left=0.065, right=0.985, top=0.955, bottom=0.075)

# ====================================== (a) strains: mass AND accounting ====
# UMI mass (a dot on a log axis) and sample accounting (linear bars) in one panel: which
# strains are there, and which are flat zero.
#
# Sample accounting is DETECTION in this analysis (any viral UMI in the
# overlap-aware per-sample table), drawn at two scopes on one bar: the
# cohort's 360 gene-expression libraries (outline; the 28 V(D)J / TCR
# libraries of the 388-sample cohort cannot measure expression) and the
# 310-sample atlas that survived downstream QC (filled).
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Patch
gsa = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, :3], wspace=0.10,
                              width_ratios=[1.0, 0.82])
axa = fig.add_subplot(gsa[0, 0])
axa2 = fig.add_subplot(gsa[0, 1], sharey=axa)
# the letter sits at the page margin, left of the strain tick labels, so the saved
# page keeps the 183 mm column width
_pa = axa.get_position()
S.panel_label(axa, "a", dx=(0.010 - _pa.x0) / _pa.width, dy=1.10)

ALL8 = ["HPV16", "HPV35", "HPV33", "HPV45", "HPV18", "HPV31", "HPV52", "HPV58"]
tot = {r.hpv_type: r.umi_count for r in strain.itertuples()}
pss = pd.read_parquet(CACHE / "persample_strain.parquet")
pss = pss[pss.umi_count > 0]
atlas_ids = ATLAS_IDS
N_ATLAS = len(atlas_ids)
n_coh = pss[pss.sample_id.astype(str).isin(GEX_IDS)].groupby("hpv_type").sample_id.nunique()
n_atl = pss[pss.sample_id.isin(atlas_ids)].groupby("hpv_type").sample_id.nunique()
print(f"  a: atlas {N_ATLAS} / cohort gene-expression libraries {N_GEX} (of {int(meta.sample_id.nunique())} cohort "
      f"libraries); any-UMI atlas {n_atl.to_dict()} cohort {n_coh.to_dict()}; V(D)J / TCR libraries with viral "
      f"reads left out: {sorted(set(pss.sample_id.astype(str)) - GEX_IDS)}")
assert (N_ATLAS, N_GEX) == (310, 360) \
    and {k: int(v) for k, v in n_coh.items()} == {"HPV16": 81, "HPV33": 1, "HPV35": 1, "HPV45": 2} \
    and {k: int(v) for k, v in n_atl.items()} == {"HPV16": 77, "HPV33": 1, "HPV35": 1, "HPV45": 1}, \
    ("Fig 4a differs from the numbers asserted here (samples with any viral UMI, atlas / cohort gene-expression "
     "libraries: HPV16 77 / 81, HPV33 1 / 1, HPV35 1 / 1, HPV45 1 / 2; n 310 / 360); update this assert", N_ATLAS, N_GEX, n_atl.to_dict(), n_coh.to_dict())
ypos = np.arange(len(ALL8))[::-1]

# -- left: detection at two scopes, linear bars ------------------------------
HB = 0.62
for y, st in zip(ypos, ALL8):
    c, a = int(n_coh.get(st, 0)), int(n_atl.get(st, 0))
    if c == 0:
        # absent strains are drawn as an open marker at zero
        axa.scatter([0.0], [y], s=14, facecolors="white", edgecolors=S.NEUTRAL,
                    linewidths=0.6, zorder=4, clip_on=False)
        axa.text(2.5, y, "0", va="center", fontsize=4.4, color=S.NEUTRAL)
        continue
    axa.barh(y, c, height=HB, facecolor="white", edgecolor=S.light(S.VERM, 0.25),
             linewidth=0.6, zorder=2)
    axa.barh(y, a, height=HB, color=S.VERM, edgecolor="white", linewidth=0.3,
             zorder=3)
    axa.text(c + 2.5, y, f"{a} / {c}", va="center", fontsize=4.4, color=S.INK)
axa.set_yticks(ypos); axa.set_yticklabels(ALL8, fontsize=5.5)
axa.set_ylim(-0.6, len(ALL8) - 0.4)
axa.set_xlim(0, 112)
axa.set_xlabel("samples with any viral UMI", fontsize=5.5)
axa.grid(axis="x"); axa.set_axisbelow(True); S.despine(axa)
axa.legend(handles=[Patch(facecolor=S.VERM, edgecolor="white", lw=0.3,
                          label=f"atlas, n = {N_ATLAS}"),
                    Patch(facecolor="white", edgecolor=S.light(S.VERM, 0.25),
                          lw=0.6, label=f"cohort GEX, n = {N_GEX}")],
           loc="lower right", fontsize=4.3, handlelength=1.0, handleheight=0.8,
           handletextpad=0.4, labelspacing=0.3, borderpad=0.25)

# -- right: UMI mass, log DOTS (position encodes; length would not) ----------
FLOORX = 0.30
for y, st in zip(ypos, ALL8):
    v = tot.get(st, 0)
    if v > 0:
        axa2.plot([FLOORX, v], [y, y], color=S.GRID, lw=0.5, zorder=1)
        axa2.scatter([v], [y], s=17,
                     color=S.VERM if st == "HPV16" else S.light(S.VERM, 0.40),
                     edgecolors="white", linewidths=0.4, zorder=4)
        axa2.text(v * 1.9, y, f"{v:,}", va="center", fontsize=4.4, color=S.INK)
    else:
        axa2.scatter([FLOORX], [y], s=14, facecolors="white",
                     edgecolors=S.NEUTRAL, linewidths=0.6, zorder=4)
        axa2.text(FLOORX * 2.1, y, "0", va="center", fontsize=4.4,
                  color=S.NEUTRAL)
axa2.set_xscale("log"); axa2.set_xlim(0.10, 9e6)
axa2.tick_params(labelleft=False)
axa2.set_xlabel("viral UMIs (log, atlas)", fontsize=5.5)
axa2.grid(axis="x"); axa2.set_axisbelow(True); S.despine(axa2)

# ======================================================= (b) genome circle ====
# HPV16 is a 7,906 bp CIRCULAR genome. On the circle the URR (7,156-7,906) wraps
# into E6, the three spliced products the atlas quantifies (E6*, E1^E4, E8^E2) are
# inner arcs, and the UMI bar is log-scaled.
from pycirclize import Circos
axb = fig.add_subplot(gs[0, 3:], polar=True)
S.panel_label(axb, "b", dx=-0.16, dy=1.10)
# ORF spans = exon union per gene in assets/hpv_genes.gtf (repo root)
ORF = {  # gene: (start, end, class)
    "E6":       (104, 559, "early"),
    "E7":       (562, 858, "early"),
    "E1":       (865, 2814, "early"),
    "E2":       (2756, 3853, "early"),
    "E5_ALPHA": (3850, 4101, "early"),
    "L2":       (4237, 5658, "late"),
    "L1":       (5639, 7156, "late"),
}
SPLICED = {"E6*": ("E6star", 104, 559), "E1^E4": ("E1_E4", 880, 3620),
           "E8^E2": ("E8_E2", 1302, 3853)}
NAME = {"E5_ALPHA": "E5"}
LEN = 7906
gmap = dict(zip(genes.gene_name, genes.umis))
_tot_b = sum(gmap.get(g, 0) for g in ORF) + sum(gmap.get(k, 0) for k, _, _ in SPLICED.values())
print(f"  b: {len(ORF)} ORFs + {len(SPLICED)} spliced = {_tot_b:,} UMIs "
      f"(a says {tot.get('HPV16', 0):,})")
_c = lambda cls: S.VERM if cls == "early" else S.TEAL
circos = Circos({"HPV16": LEN}, start=0, end=360)
sec = circos.sectors[0]
sec.text("HPV16\n7,906 bp", r=0, size=5.2, color=S.INK)
orf_t = sec.add_track((79, 89))
orf_t.rect(7156, LEN, fc=S.GRID, ec="none")
orf_t.text("URR", (7156 + LEN) / 2, r=84, size=3.8, color=S.INK_SOFT,
           adjust_rotation=True)
for k, (s0, s1, cls) in ORF.items():
    orf_t.arrow(s0, s1, fc=_c(cls), ec="white", lw=0.3)
    orf_t.text(NAME.get(k, k), (s0 + s1) / 2, r=94, size=4.6, color=S.INK,
               adjust_rotation=True)
orf_t.xticks_by_interval(1000, outer=False, tick_length=1.2, label_size=3.6,
                         label_formatter=lambda v: f"{v / 1000:.0f} kb",
                         line_kws=dict(lw=0.4, color=S.RULE),
                         text_kws=dict(color=S.INK_SOFT))
spl_t = sec.add_track((68, 76))
for i, (k, (_, s0, s1)) in enumerate(SPLICED.items()):
    _r = 75 - i * 2.6
    spl_t.rect(s0, s1, r_lim=(_r - 1.0, _r), fc=S.light(S.VERM, 0.45), ec="none")
bar_t = sec.add_track((36, 66))
bar_t.axis(fc="#F4F4F2", ec="none")
_xs = np.array([(s0 + s1) / 2 for s0, s1, _ in ORF.values()])
_ws = np.array([s1 - s0 for s0, s1, _ in ORF.values()])
_vals = np.array([gmap.get(k, 0) for k in ORF])
_lv = np.log10(np.maximum(_vals, 1))
bar_t.grid(y_grid_num=4, lw=0.3, color="white", ls="-")
bar_t.bar(_xs, _lv, width=_ws, fc=[_c(c) for _, _, c in ORF.values()],
          ec="white", lw=0.3, vmin=0, vmax=6)
for x, v, l in zip(_xs, _vals, _lv):
    # value along the radius, centred in the bar when the bar is tall enough
    # to hold ~7 characters, otherwise centred just beyond its end
    inside = l > 3.6
    bar_t.text(f"{v:,}", x, r=(36 + 15 * l / 6) if inside else (36 + 30 * l / 6 + 5.5),
               size=3.6, color="white" if inside else S.INK,
               orientation="vertical", adjust_rotation=True)
# The radial scale cannot be yticks: on a one-sector circle the sector's start
# and end are the same seam (0 kb). The URR gap has no bar, so the grid rings are
# named there instead.
for _l, _lab in ((0, "1"), (2, "10$^2$"), (4, "10$^4$"), (6, "10$^6$")):
    bar_t.text(_lab, 7530, r=36 + 30 * _l / 6, size=3.3, color=S.INK_SOFT,
               adjust_rotation=False)
circos.plotfig(ax=axb)
axb.legend(handles=[Patch(facecolor=S.VERM, label="early ORF"),
                    Patch(facecolor=S.TEAL, label="late ORF"),
                    Patch(facecolor=S.light(S.VERM, 0.45),
                          label="spliced: " + "; ".join(
                              f"{k} {gmap.get(v[0], 0):,}" for k, v in SPLICED.items())),
                    Patch(facecolor=S.GRID, label="URR")],
           loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, fontsize=4.2,
           handlelength=0.9, handleheight=0.8, handletextpad=0.4,
           columnspacing=0.9, frameon=False)
axb.text(0.5, 1.06, "viral UMIs per ORF (log, atlas)", transform=axb.transAxes,
         ha="center", va="bottom", fontsize=5.2, color=S.INK_SOFT)

# ========================================================== (g) rank plot ====
axc = fig.add_subplot(gs[2, 3:])
S.panel_label(axc, "g", dx=-0.145, dy=1.12)
# Gene-expression (GEX) libraries only (GEX_IDS above): the 7 V(D)J / TCR libraries with viral reads are
# not detections.
ps = persamp.merge(meta.loc[_gex, ["sample_id", "hpv_status"]], on="sample_id", how="inner")
ps["hpv"] = ps.hpv_status.fillna("Unlabelled")
ps = ps[ps.umis > 0].sort_values("umis", ascending=False).reset_index(drop=True)
_c3 = [int((ps.hpv == k).sum()) for k in ("Positive", "Negative", "Unlabelled")]
print(f"  g: {len(ps)} of {N_GEX} gene-expression libraries with any viral UMI "
      f"({len(persamp[persamp.umis > 0]) - len(ps)} V(D)J / TCR libraries with viral reads left out); "
      f"author-reported positive/negative/unlabelled {_c3}")
assert N_GEX == 360 and len(ps) == 84 and _c3 == [74, 9, 1], \
    ("Fig 4g differs from the numbers asserted here (74 / 9 / 1 of 84 gene-expression "
     "libraries with any viral UMI, of 360); update this assert",
     S.META_DIR, N_GEX, len(ps), _c3)
# panel g is exactly the set the concordance table scores as expression-positive (any viral UMI)
_meas = set(conc.sample_id.astype(str)[conc.measured_positive.astype(str).str.lower().isin(["true", "1", "yes"])])
assert set(ps.sample_id.astype(str)) == _meas, \
    ("Fig 4g is not the concordance table's expression-positive set",
     sorted(set(ps.sample_id.astype(str)) ^ _meas)[:6])
# The author-negative and unlabelled samples are a small minority of the dots. Rank
# order is drawn once as a thin grey step underneath; the dots sit on it with a white
# rim, the minority classes on top and larger, and the legend carries each class's
# count (asserted below: the positive / negative / unlabelled split of the legend).
axc.step(ps.index, ps.umis, where="mid", color=S.GRID, lw=0.7, zorder=1)
for k, sz, z in (("Positive", 9, 3), ("Negative", 16, 5), ("Unlabelled", 16, 5)):
    m = ps.hpv == k
    axc.scatter(ps.index[m], ps.umis[m], s=sz, color=S.HPV_MARK[k],
                edgecolors="white", linewidths=0.35, zorder=z,
                label=(f"HPV {k.lower()}" if k != "Unlabelled" else "unlabelled")
                      + f" ({int(m.sum())})")
# and a tick under each minority sample so its rank is readable off the axis
for k in ("Negative", "Unlabelled"):
    for i in ps.index[ps.hpv == k]:
        axc.plot([i, i], [0.62, 0.78], color=S.HPV_MARK[k], lw=0.7, zorder=4,
                 clip_on=False)
axc.set_yscale("log")
axc.set_xlabel(f"sample rank ({len(ps)} of {N_GEX} GEX libraries with any UMI)")
axc.set_ylabel("viral UMIs (log, overlap-aware)")
axc.grid(axis="y"); axc.set_axisbelow(True)
S.despine(axc)
axc.set_ylim(0.62, 8e5)
axc.legend(loc="upper right", handletextpad=0.2, fontsize=4.8)

# ======================================================== (e) paired plot ====
# a thin right pad keeps the exemplar names (they overhang the axes) inside the canvas margin
axf = fig.add_subplot(GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1, 4:], wspace=0.0,
                                              width_ratios=[1.0, 0.055])[0, 0])
S.panel_label(axf, "e", dx=-0.095, dy=1.12)
# These samples are the resource's built-in negative control: the 21
# EXPECTED_LOW_nontumor samples, each drawn from an author-reported HPV-POSITIVE
# patient, each carrying exactly zero viral UMIs, each with a paired tumour (15 of
# which carry virus). The assert below pins these counts.
exp = conc[conc.concordance == "EXPECTED_LOW_nontumor"].merge(
    meta[["sample_id", "donor_id", "tissue_category"]], on="sample_id", how="left")
exp = exp.merge(persamp[["sample_id", "umis"]], on="sample_id",
                how="left").fillna({"umis": 0})
# tumour tissue = the "Tumor Tissue" level; lymph-node
# metastases are their own level and are not paired here
tum = meta[meta.tissue_category.astype(str) == "Tumor Tissue"]
tum = tum.merge(persamp[["sample_id", "umis"]], on="sample_id",
                how="left").fillna({"umis": 0})
pairs = []
for _, r in exp.iterrows():
    # pair on donor_id (dataset-wide), not patient_id (study-scoped labels
    # collide across studies); the exemplar label shown is the source label
    t = tum[tum.donor_id == r.donor_id]
    if len(t):
        pairs.append((str(r.donor_id).split("-", 1)[1], float(r.umis), float(t.umis.max())))
pairs.sort(key=lambda p: -p[2])

FLOOR = 0.45                      # log axis needs a visible home for exact zeros
for pid, nv, tv in pairs:
    lit = tv > 0
    axf.plot([0, 1], [max(nv, FLOOR), max(tv, FLOOR)],
             color=S.light(S.VERM, 0.55) if lit else S.GRID,
             lw=0.7 if lit else 0.5, zorder=2 if lit else 1)
# RULE (dark neutral), not BLUE: these are HPV-POSITIVE patients' non-tumour
# samples, and blue is "HPV negative" in g.
axf.scatter([0] * len(pairs), [max(p[1], FLOOR) for p in pairs], s=13,
            color=S.RULE, zorder=4, edgecolors="white", linewidths=0.3)
axf.scatter([1] * len(pairs), [max(p[2], FLOOR) for p in pairs], s=13,
            color=[S.VERM if p[2] > 0 else S.NEUTRAL for p in pairs],
            zorder=4, edgecolors="white", linewidths=0.3)
# name the three exemplars; their values are not printed (they would overrun into d's
# right-hand rate labels). The labels sit within ~2x of each other on a log axis, so they
# are pushed apart: the middle exemplar keeps its own height and the other two fan out
# 2.2x above / below it, so each leader runs to its own label without passing another one
lab_y = [p[2] for p in pairs[:3]]
lab_y[0] = max(lab_y[0], lab_y[1] * 2.2)
lab_y[2] = min(lab_y[2], lab_y[1] / 2.2)
for (pid, nv, tv), ly in zip(pairs[:3], lab_y):
    axf.annotate(f"{pid}", xy=(1.02, tv), xytext=(1.15, ly),
                 fontsize=4.8, va="center", ha="left", color=S.INK,
                 arrowprops=dict(arrowstyle="-", lw=0.45, color=S.INK_SOFT,
                                 shrinkA=0, shrinkB=1))

# every non-tumour sample sits at exactly zero, so 21 markers overplot as one --
# say so rather than letting the panel read as n=1
axf.annotate(f"n = {len(pairs)}, all 0", xy=(0, FLOOR), xytext=(-0.26, 5.0),
             fontsize=5, color=S.RULE, ha="left", va="bottom",
             arrowprops=dict(arrowstyle="-", lw=0.35, color=S.RULE))
n_dark = sum(1 for p in pairs if p[2] == 0)
print(f"  e: {len(pairs)} non-tumour / tumour pairs; non-tumour viral UMIs {sum(p[1] for p in pairs):g}; "
      f"{len(pairs) - n_dark} tumours virus-positive, {n_dark} zero; top 3 {[int(p[2]) for p in pairs[:3]]}")
# the "n = 21, all 0" annotation below is typed text: it must stay true
assert all(p[1] == 0 for p in pairs) and (len(pairs), len(pairs) - n_dark, n_dark) == (21, 15, 6), \
    ("Fig 4e differs from the numbers asserted here (21 pairs, all non-tumour at 0, 15 tumours lit, 6 at 0); "
     "update this assert", len(pairs), n_dark)
if n_dark:
    axf.annotate(f"{n_dark} also at 0", xy=(1, FLOOR),
                 xytext=(0.42, 0.9), fontsize=5, color=S.NEUTRAL,
                 ha="left", va="bottom",
                 arrowprops=dict(arrowstyle="-", lw=0.35, color=S.NEUTRAL))
axf.set_yscale("log"); axf.set_xlim(-0.30, 1.36)
axf.set_xticks([0, 1])
axf.set_xticklabels(["non-tumour\n(HPV+ patient)", "paired tumour"], fontsize=5.5)
axf.set_ylabel("viral UMIs (log, overlap-aware)")
axf.axhline(FLOOR, color=S.NEUTRAL, lw=0.5, ls=(0, (2, 2)))
axf.text(-0.27, FLOOR, "0", fontsize=5, color=S.NEUTRAL, va="bottom")
axf.grid(axis="y"); axf.set_axisbelow(True)
S.despine(axf)

# ========================================================== (d) mosaic ====
# Mosaic (Marimekko): row height is the row's n, the split inside each row is
# the expression call, and the two rates quoted are the widths of the two
# filled cells. The "unlabelled" row has no ground truth and is not part of the
# 2x2 -- it is drawn apart and filled solid light gray (S.ABSENT_LIGHT: INK_300
# is already "expression -" here), in the figure's one vocabulary for absence.
# The mosaic itself takes the middle 52% of the cell; the row labels and the
# rate labels live in the flanking columns.
_gse = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1, 2:4], wspace=0.0,
                               width_ratios=[0.56, 1.0, 0.54])
axe = fig.add_subplot(_gse[0, 1])
S.panel_label(axe, "d", dx=-0.62, dy=1.12)
# restrict to the released atlas (drops 50 of the 360 concordance rows)
cm = conc[conc.sample_id.astype(str).isin(ATLAS_IDS)].copy()
assert len(cm) == len(ATLAS_IDS) == 310, (len(cm), len(ATLAS_IDS))
cm["clin"] = cm.clin_hpv.fillna("Unlabelled")
cm["meas"] = np.where(cm.measured_positive.astype(str).str.lower().isin(
    ["true", "1", "yes"]), "expression +", "expression -")
rows = ["Positive", "Negative", "Unlabelled"]
cols = ["expression +", "expression -"]
M = np.array([[((cm.clin == r) & (cm.meas == c)).sum() for c in cols] for r in rows])
n_row = M.sum(1); n_all = int(M.sum())
SENS, SPEC = M[0, 0] / n_row[0], M[1, 1] / n_row[1]
print(f"  d: n={n_all} rows pos/neg/unl {n_row.tolist()} 2x2 {M.tolist()} "
      f"sens {SENS:.3f} spec {SPEC:.3f}")
# must equal the 'any' gate on the 279 labelled atlas samples (see f): 103 positives, 9 false positives.
assert n_row.tolist() == [103, 176, 31] and M[:2].tolist() == [[70, 33], [9, 167]], \
    ("Fig 4d differs from the numbers asserted here; update this "
     "assert", S.META_DIR, n_row.tolist(), M.tolist())
assert M[2, 0] == 0
GAP, GAP2 = 0.035, 0.09          # between 2x2 rows; before the unlabelled row
_y = 1.0
for i, r in enumerate(rows):
    h = n_row[i] / n_all * (1 - GAP - GAP2)
    y0 = _y - h
    wp = M[i, 0] / n_row[i]
    unl = r == "Unlabelled"
    for x0, w, val, fc in ((0, wp, M[i, 0], S.VERM), (wp, 1 - wp, M[i, 1], S.INK_300)):
        # unlabelled row: lighter grey fill (it has 0 expression-positive samples)
        if w <= 0:        # a zero-width rectangle would still draw its edge
            continue
        axe.add_patch(Rectangle((x0, y0), w, h, facecolor=fc if not unl else S.ABSENT_LIGHT,
                                edgecolor=S.INK_300 if unl else "white",
                                linewidth=0.5, zorder=2))
        if w > 0.13:
            axe.text(x0 + w / 2, y0 + h / 2, f"{val}", ha="center", va="center",
                     fontsize=6.0, zorder=4,
                     color=("white" if fc == S.VERM else S.INK) if not unl else S.INK_SOFT)
    axe.text(-0.03, y0 + h / 2, f"author-reported {r.lower()}\nn = {n_row[i]}", ha="right",
             va="center", fontsize=4.8, color=S.INK, linespacing=1.2)
    right = {"Positive": f"sensitivity\n{SENS:.1%}",
             "Negative": f"specificity\n{SPEC:.1%}",
             "Unlabelled": f"{M[i, 0]} +, {M[i, 1]} -\nno ground truth"}[r]
    axe.text(1.04, y0 + h / 2, right, ha="left", va="center", fontsize=4.4,
             color=S.INK if not unl else S.INK_SOFT, linespacing=1.2)
    _y = y0 - (GAP2 if i == 1 else GAP)
axe.set_xlim(0, 1); axe.set_ylim(0, 1)
axe.set_xticks([]); axe.set_yticks([])
S.despine(axe, keep=())
# at x1.10 the two headers (each ~12 mm) do not fit side by side over a 21 mm mosaic, so the
# right-hand one starts at the left edge of its own (grey) column and runs on past the mosaic's
# right edge: one baseline, 2 mm apart, each header leading into its column.
_xneg = M[0, 0] / (M[0, 0] + M[0, 1])
for x, lab, fc, ha in ((0.0, "expression +", S.VERM, "left"), (_xneg + 0.015, "expression -", S.INK_SOFT, "left")):
    axe.text(x, 1.02, lab, ha=ha, va="bottom", fontsize=4.8, color=fc, clip_on=False)
print(f"  d: n = {n_all} atlas samples, overlap-aware")

# ============================================ (c) is the signal epithelial? ===
# Per compartment, two numbers:
#
#   x  what fraction of the compartment's cells carry any viral UMI
#   y  how many viral UMIs a positive cell of that compartment carries
#
axg = fig.add_subplot(gs[1, :2])
S.panel_label(axg, "c", dx=-0.22, dy=1.12)
comp = pd.read_parquet(CACHE / "hpv_compartment_overlap.parquet")
comp = comp.rename(columns={"comp": "compartment"})
comp["per_pos"] = comp.umis / comp.pos.replace(0, np.nan)
comp["rate"] = comp.pos / comp.n * 100
comp["share"] = comp.umis / comp.umis.sum() * 100
comp = comp.dropna(subset=["per_pos"]).sort_values("share", ascending=False)

def _area(sh):
    return 4 + 74 * np.sqrt(sh / 100.0)

axg.scatter(comp.rate, comp.per_pos, s=_area(comp.share.values),
            c=[S.COMPARTMENT.get(str(c), S.NEUTRAL) for c in comp.compartment],
            edgecolors="white", linewidths=0.5, zorder=4)

# labels pushed apart in LOG space, largest mass first (same idea as Fig. 3a)
placed = []
for _, r in comp.iterrows():
    lx, ly = np.log10(r.rate), np.log10(r.per_pos)
    x, y = lx + 0.105, ly + 0.022
    for _ in range(160):
        bad = [q for q in placed if np.hypot((x - q[0]) / 1.7, y - q[1]) < 0.105]
        if not bad:
            break
        y -= 0.040
    placed.append((x, y))
    axg.annotate(str(r.compartment), xy=(r.rate, r.per_pos),
                 xytext=(10 ** x, 10 ** y), fontsize=4.2, va="center",
                 ha="left", color=S.INK, zorder=5,
                 arrowprops=dict(arrowstyle="-", lw=0.3, color=S.INK_300,
                                 shrinkA=0, shrinkB=1))
axg.set_xscale("log"); axg.set_yscale("log")
axg.set_xlim(0.07, 40); axg.set_ylim(1.9, 90)
# a log axis spanning 1.9-90 carries ONE major tick (10); name the minors
from matplotlib.ticker import FixedLocator, NullLocator
axg.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
axg.yaxis.set_minor_locator(NullLocator())
axg.set_yticklabels(["2", "5", "10", "20", "50"])
print("  c: overlap-aware UMIs on the atlas cells")
axg.set_xlabel("cells carrying any viral UMI (%, log)")
axg.set_ylabel("viral UMIs per positive cell (log)")
axg.grid(); axg.set_axisbelow(True); S.despine(axg)
hg = [plt.Line2D([], [], marker="o", ls="", color=S.INK_300,
                 ms=np.sqrt(_area(v)), label=f"{v:g}%") for v in (1.0, 10.0, 100.0)]
axg.legend(handles=hg, loc="lower right", title="% of viral mass",
           title_fontsize=4.3, fontsize=4.3, labelspacing=1.05,   # centre pitch >= the 100 % bubble radius + the 10 % one
           handletextpad=0.5, borderpad=0.25, frameon=False)

# ================================================= (f) detection gate sweep ====
# Panel d marks the any-detection call; this panel sweeps the per-sample UMI cut behind it.
#
# Scope: the sweep (v3_concordance_umi_sweep.tsv) scores the 279 author-labelled
# samples of the atlas (103 positive / 176 negative), exactly the labelled rows of panel d,
# against the author-reported labels with no exclusion. The three gates are recomputed
# here from those same samples; the cell-level gates count cells with >=2 viral UMIs.
#
#   any                    >=1 viral UMI in the sample (conc.measured_positive);
#                          identical to the sweep's first point -> drawn ON it
#   >=1 cell with >=2 UMIs  } cell-level gates: they count CELLS that carry >=2
#   >=2 cells with >=2 UMIs } viral UMIs, so they are not points of a sweep over
#                          per-sample UMI totals. Drawing them at some x on that
#                          axis would imply a UMI threshold they do not have, so
#                          they get their own narrow column to the right, titled
#                          as cell-level gates, sharing only the y (rate) axis.
_gsg = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[2, :3], wspace=0.06,
                               width_ratios=[1.0, 0.40])
axh = fig.add_subplot(_gsg[0, 0])
axc2 = fig.add_subplot(_gsg[0, 1], sharey=axh)
S.panel_label(axh, "f", dx=-0.15, dy=1.12)

sw = pd.read_csv(V3S / "v3_concordance_umi_sweep.tsv", sep="\t")
sw = sw.sort_values("umi_threshold")
_n_sw = int((sw.TP + sw.FP + sw.FN + sw.TN).iloc[0])
assert (sw.TP + sw.FP + sw.FN + sw.TN).nunique() == 1 and _n_sw == 279, _n_sw

# the gates, from the atlas-scope labelled samples + per-cell viral counts
_lab = conc[conc.sample_id.astype(str).isin(ATLAS_IDS)
            & conc.clin_hpv.isin(["Positive", "Negative"])].copy()
_pc = persamp.set_index("sample_id").cells_ge2          # cells with >=2 viral UMIs
_lab["c2"] = _lab.sample_id.map(_pc).fillna(0)           # absent sample = 0 cells
_lab["any"] = _lab.measured_positive.astype(str).str.lower().isin(["true", "1", "yes"])
_pos = (_lab.clin_hpv == "Positive").values
_NP, _NN = int(_pos.sum()), int((~_pos).sum())
print(f"  f: {len(_lab)} labelled atlas samples = {_NP} author-reported positive + {_NN} negative")
assert len(_lab) == _n_sw == 279 and (_NP, _NN) == (103, 176), \
    ("Fig 4f header counts differ from those asserted here (103 positive, 176 negative); "
     "update this assert", S.META_DIR, _NP, _NN)
def _gate(call):
    call = np.asarray(call, bool)
    tp, fp = int((call & _pos).sum()), int((call & ~_pos).sum())
    return dict(tp=tp, fp=fp, sens=tp / _NP, spec=1 - fp / _NN,
                fp_ids=_lab.sample_id.astype(str)[call & ~_pos].tolist())
GATES = {"any": _gate(_lab["any"]),
         "c1": _gate(_lab.c2 >= 1),
         "c2": _gate(_lab.c2 >= 2)}
# one line per gate
for _k, _g in GATES.items():
    print(f"  f gate {_k}: sens {_g['tp']}/{_NP} = {_g['sens']:.1%} ({_g['sens']:.3f}), "
          f"spec {_NN - _g['fp']}/{_NN} = {_g['spec']:.1%} ({_g['spec']:.3f}), FP {_g['fp']}: "
          f"{', '.join(_g['fp_ids'])}")
# the gate counts, and the any gate == sweep first point
assert (GATES["any"]["tp"], GATES["any"]["fp"]) == (70, 9)
assert (GATES["c1"]["tp"], GATES["c1"]["fp"]) == (66, 6)
assert (GATES["c2"]["tp"], GATES["c2"]["fp"]) == (64, 2)
assert [round(GATES[k]["sens"], 3) for k in GATES] == [0.680, 0.641, 0.621]
assert [round(GATES[k]["spec"], 3) for k in GATES] == [0.949, 0.966, 0.989]
# The >=2-cell gate's false positives are checked against the release metadata flag
# (hpv_status_flag: author-Negative AND >=2 cells each with >=2 UMIs, evaluated on the
# same per-cell viral tables).
_flagged = set(meta.sample_id[meta.hpv_status_flag.eq("author_negative_expression_positive")].astype(str))
assert set(GATES["c2"]["fp_ids"]) == _flagged & set(_lab.sample_id.astype(str)), \
    (GATES["c2"]["fp_ids"], sorted(_flagged))
_s0 = sw.iloc[0]
# the sweep file must have been scored on these same labels (denominators) and start at the any gate
assert (int(_s0.TP + _s0.FN), int(_s0.FP + _s0.TN)) == (_NP, _NN), \
    ("v3_concordance_umi_sweep.tsv was scored on other labels; regenerate it", V3S, int(_s0.TP + _s0.FN), int(_s0.FP + _s0.TN))
assert _s0.umi_threshold == 0 and (int(_s0.TP), int(_s0.FP)) == (GATES["any"]["tp"], GATES["any"]["fp"]) == (70, 9) \
    and round(_s0.sensitivity, 3) == 0.680 and round(_s0.specificity, 3) == 0.949

xt = sw.umi_threshold.clip(lower=0.7)          # 0 -> plottable on a log axis
axh.plot(xt, sw.sensitivity, color=S.VERM, lw=1.3, label="sensitivity", zorder=3)
axh.plot(xt, sw.specificity, color=S.BLUE, lw=1.3, label="specificity", zorder=3)
axh.scatter(xt, sw.sensitivity, s=5, color=S.VERM, zorder=4, linewidths=0)
axh.scatter(xt, sw.specificity, s=5, color=S.BLUE, zorder=4, linewidths=0)

def _open_pair(ax, x, g):
    ax.axvline(x, color=S.INK_300, lw=0.45, ls=(0, (2, 2)), zorder=1)
    ax.scatter([x, x], [g["sens"], g["spec"]], s=13, facecolors="white",
               edgecolors=[S.VERM, S.BLUE], linewidths=0.8, zorder=6, clip_on=False)

_a = GATES["any"]
_open_pair(axh, 0.7, _a)
axh.annotate(f"any viral UMI (\u22651)\nsens {_a['sens']:.3f} / spec {_a['spec']:.3f}"
             f"\n{_a['fp']} false positives",
             xy=(0.7, _a["sens"]), xytext=(11, -19), textcoords="offset points",
             fontsize=4.2, color=S.INK, va="top", ha="left",
             arrowprops=dict(arrowstyle="-", lw=0.35, color=S.INK_300,
                             relpos=(0.0, 1.0), shrinkA=0, shrinkB=2))
axh.set_xscale("log")
axh.set_xlabel("viral UMI threshold per sample (log; leftmost = any detection)")
axh.set_ylabel("rate")
axh.set_ylim(0, 1.06)
axh.legend(loc="center right", fontsize=4.7, handlelength=1.0,
           handletextpad=0.4, labelspacing=0.25)
axh.grid(); axh.set_axisbelow(True); S.despine(axh)

# -- side column: the two cell-level gates (no UMI-threshold axis) -------------
# Two x positions, named by their tick labels; each column's numbers sit directly
# under its own markers (no leaders, no label boxes), clear of the other column.
axc2.set_xlim(0.45, 2.55)
_YT = 1.06                                   # axes top (axh.set_ylim)
for _x, _k in ((1.0, "c1"), (2.0, "c2")):
    _g = GATES[_k]
    # column guide, broken where the numbers sit so no line runs through the text
    for _ya, _yb in ((0.0, 0.36), (_g["sens"] + 0.03, _YT)):
        axc2.plot([_x, _x], [_ya, _yb], color=S.INK_300, lw=0.45,
                  ls=(0, (2, 2)), zorder=1)
    axc2.scatter([_x, _x], [_g["sens"], _g["spec"]], s=13, facecolors="white",
                 edgecolors=[S.VERM, S.BLUE], linewidths=0.8, zorder=6, clip_on=False)
    axc2.text(_x, _g["sens"] - 0.045,
              f"sens {_g['sens']:.3f}\nspec {_g['spec']:.3f}\n{_g['fp']} FP",
              fontsize=4.2, color=S.INK, va="top", ha="center", zorder=7,
              linespacing=1.25)
axc2.set_xticks([1.0, 2.0])
axc2.set_xticklabels(["\u22651 cell", "\u22652 cells"], fontsize=4.4)
axc2.tick_params(axis="x", length=0, pad=2)
axc2.tick_params(axis="y", labelleft=False, left=False)
axc2.set_title("cell-level gates\n(cells with \u22652 UMIs;\nnot UMI thresholds)",
               fontsize=4.4, color=S.INK_SOFT, pad=3, linespacing=1.15)
axc2.grid(axis="y"); axc2.set_axisbelow(True)
S.despine(axc2, keep=("bottom",))

import page_fit
page_fit.fit_width(fig)     # saved page exactly 183 mm (Nature double column), centred on the ink
print("writing", S.save(fig, str(OUT / "Figure4_hpv")))
