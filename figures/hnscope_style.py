"""Shared figure style for the HNSCope Data Descriptor.

Single source of truth for palette, typography and canvas geometry, so all seven
figures are one visual system.

Colours come from the Okabe-Ito qualitative palette; widths, ink ramp and stroke
weights are set in this module. Nothing here is a taste choice -- every categorical set was run
through the dataviz validator in --pairs all mode (the correct test for a UMAP,
where any two categories can end up spatially adjacent), and only THREE chromatic
hues survive that test inside the usable lightness band. So:

    hue  = lineage        (blue immune / vermillion epithelial / teal stromal)
    step = subtype        (lightness within the family, ordered by abundance)
    labels are mandatory  wherever more than three categories are shown at once
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

# ----------------------------------------------------------------- core triad
# Sourced from the Okabe-Ito qualitative palette. Our three lineage hues map onto it almost
# 1:1, and the mapped triad passes the dataviz validator in --pairs all mode:
#   lightness PASS | chroma PASS | CVD worst dE 11.0 deutan | normal floor 18.7
#   | contrast >= 3:1 PASS
#
# The DS ships the FULL 8-colour Okabe-Ito set, which we deliberately do NOT
# adopt: as a categorical set on white it fails (black is outside the lightness
# band and has no chroma, yellow is far too light, and four of the eight fall
# below 3:1 contrast). Okabe-Ito optimises CVD distinctness, not contrast on
# paper. We never need eight flat hues anyway -- see the hue/lightness note in
# the module docstring.
BLUE = "#0072B2"        # DS --qual-6   host / immune
VERM = "#D55E00"        # DS --qual-7   viral / malignant  (the "signal" colour)
TEAL = "#009E73"        # DS --qual-4   stroma / structure
NEUTRAL = "#6B6B6B"     # DS --ink-500  unresolved -- always labelled (absence itself is ABSENT, below)

# DS ink ramp. INK_SOFT is muted text; RULE is what axes and spines are drawn in.
INK = "#111111"         # DS --ink-900 / --figure-ink
RULE = "#3D3D3D"        # DS --ink-700 / --figure-rule
INK_SOFT = "#6B6B6B"    # DS --ink-500 / --text-muted
INK_400 = "#8F8F8F"     # DS --ink-400
INK_300 = "#C4C4C4"     # DS --ink-300
GRID = "#DEDEDE"        # DS --ink-200 / --figure-grid
INK_100 = "#EFEFEF"     # DS --ink-100
SURFACE = "#FFFFFF"     # DS --paper

# DS stroke weights (pt): hairline 0.25 | axis 0.5 | data 0.75 | emphasis 1.0
STROKE_HAIRLINE = 0.25
STROKE_AXIS = 0.5
STROKE_DATA = 0.75
STROKE_EMPHASIS = 1.0

# ------------------------------------------- lineage families (hue + lightness)
# Rebased on the DS hues by blending toward black/white; ordered darkest ->
# lightest, which is also most -> least abundant.
IMMUNE = ["#003F62", "#0072B2", "#4C9CC9", "#8CC0DC", "#A6CFE6"]
STROMAL = ["#005C43", "#009E73", "#6BC7AE"]
EPITHELIAL = ["#803800", "#D55E00", "#E7A26B"]

COMPARTMENT = {
    "T cell": IMMUNE[0],
    "Myeloid": IMMUNE[1],
    "B cell": IMMUNE[2],
    "NK": IMMUNE[3],
    "Mast": IMMUNE[4],
    "Epithelial": EPITHELIAL[1],
    "Fibroblast": STROMAL[0],
    "Endothelial": STROMAL[1],
    "Pericyte": STROMAL[2],
    "Unresolved": NEUTRAL,
}
COMPARTMENT_ORDER = [
    "T cell", "Epithelial", "Myeloid", "B cell", "Fibroblast",
    "NK", "Endothelial", "Unresolved", "Mast", "Pericyte",
]

# ------------------------------------------------------ study identity (12)
# Studies are a nominal identity, and the reader has to tell twelve of them
# apart inside ONE stacked bar (Fig 3d). Built in OKLCH from four hue families
# no other palette claims -- crimson 15 deg, gold ~90, lime 128, violet 295 --
# at three lightness levels each, so nothing here is a blue (immune), a
# vermillion (epithelial / HPV+), a teal (stroma) or the reserved purple.
# LIST ORDER IS THE STACK ORDER (study 1 = most cells): neighbours alternate
# family AND lightness level, which is what clears the protan/deutan check
# (worst adjacent pair dE 11.1; normal-vision worst 19.2; every slot inside
# L 0.43-0.77 and C >= 0.10). Validated with a palette checker;
# regenerate with oklch_palette.py if a slot changes. The four
# light slots sit below 3:1 on white, so a study track must always carry its
# legend and a white hairline between segments.
STUDY = [
    "#CD5766",  # crimson  mid
    "#7A5A00",  # gold     dark
    "#B09BEE",  # violet   light
    "#69931A",  # lime     mid
    "#9D2A3F",  # crimson  dark
    "#C8A83A",  # gold     light
    "#8B6DD2",  # violet   mid
    "#426900",  # lime     dark
    "#EC8A92",  # crimson  light
    "#A47E00",  # gold     mid
    "#6343A4",  # violet   dark
    "#95B964",  # lime     light
]

# "Absent" vocabulary (no figure uses hatching; absence is always a solid grey):
#   ABSENT (INK_300)  = absent / unlabelled / not scored AREA FILL, everywhere.
#   ABSENT_LIGHT (INK_100) + a hairline = ONLY where INK_300 already carries
#       another meaning in the same panel (currently just fig04e, whose
#       "expression -" cells are INK_300).
#   HPV_MARK = the same three classes for MARKS (points, density lines, ticks,
#       legend lines). Marks need >= 3:1 on white and INK_300 is ~1.7:1, so the
#       "unlabelled" mark is INK_400; ABSENT stays for area fills.
ABSENT = INK_300
ABSENT_LIGHT = INK_100

HPV = {"Positive": VERM, "Negative": BLUE, "Unlabelled": ABSENT}          # area fills
HPV_MARK = {"Positive": VERM, "Negative": BLUE, "Unlabelled": INK_400}    # point / line marks

# ------------------------------------------------------------------- 10x kit
# ONE definition of the 10x kit variable for every figure (Figs 1c and 2c draw it,
# Fig 7b scores it). Vocabulary = the `chemistry_kit` identifiers of the release
# tables: the chemistry Cell Ranger itself used for each released matrix, where
# SC5P-R2 and SC5P-PE are run modes of the one 5' kit. Order = the order figures draw
# the levels.
KIT_TERM = "10x kit"                   # the one name panels, legends and captions use for it
KITS = ("3prime_v2", "3prime_v3", "5prime")
KIT_LAB = {"3prime_v2": "3\u2032 v2", "3prime_v3": "3\u2032 v3", "5prime": "5\u2032"}
# Palette. A kit is a property of the assay, not of a cell type, so it may not borrow a
# lineage colour (the stromal greens, for example, would read as Fibroblast / Endothelial /
# Pericyte, as for the mixing-entropy ramp below). Every hue family in use is claimed (lineage: blue, vermillion / brown, teal;
# study: crimson, gold, lime, violet; diagnostic: purple), so the kit takes the two hue
# windows between them that nothing claims: cyan (about 207 deg, between teal 174 and blue
# 232) and indigo (about 270 deg, between blue 244 and violet 295). The two 3' kits share
# the indigo hue in two lightness steps (v2 dark, v3 lighter) and 5' is cyan, so the
# palette reads "two versions of the 3' kit, and the 5' kit". Validated with
# a palette checker (categorical, light mode, all pairs, surface #fcfcfb): lightness band PASS, chroma floor PASS, CVD separation PASS (worst pair
# 14.6 OKLab dE x100 under deutan, target 8), normal-vision floor PASS (16.2, floor 15),
# contrast vs surface PASS (all three >= 3:1). Colour is still never the only code: the
# kit is named on the panels (tick labels in Fig 1c, legend in Fig 2c).
KIT_COL = {"3prime_v2": "#394C94",    # indigo, dark      OKLCH L 0.44 C 0.12 h 270
           "3prime_v3": "#5870E7",    # indigo, lighter   OKLCH L 0.59 C 0.18 h 271
           "5prime":    "#009BAB"}    # cyan              OKLCH L 0.63 C 0.11 h 208


def require_kits(values, where):
    """Stop unless every value is one of KITS.

    A figure that keeps a fixed list of levels drops a sample whose kit is blank or
    unlisted without a word, so
    every script that draws the kit calls this on the samples it is about to draw.
    """
    from collections import Counter
    bad = Counter("(blank)" if v is None or v != v or v == "" else str(v) for v in values if v not in KITS)
    assert not bad, f"{where}: samples without a known {KIT_TERM} ({sum(bad.values())}): {dict(bad)}"


# ------------------------------------------------- sequential + diverging ramps
def _ramp(name, light, dark):
    return LinearSegmentedColormap.from_list(name, [light, dark])

CMAP_VIRAL = _ramp("viral", "#FBEFE6", "#7C3700")     # magnitude of viral signal
CMAP_COUNT = _ramp("count", "#E6F1F7", "#003B5D")     # cell / sample counts
# Host marker expression. NEUTRAL BY NECESSITY, not by taste: viral owns brown,
# counts own blue, stroma owns green, and PURPLE is reserved below as the
# diagnostic hue no lineage claims. A purple expression ramp would read as a sibling of
# the mixing-entropy map. With the lineage chunks carrying identity beside it,
# magnitude is the only job left here.
CMAP_EXPR  = _ramp("expr",  "#EFEFEC", "#2E2A28")
CMAP_STROMA = _ramp("stroma", "#E6F5F1", "#00573F")
CMAP_DIVERGE = LinearSegmentedColormap.from_list(     # polarity, gray midpoint
    "diverge", [BLUE, INK_100, VERM])

# A DIAGNOSTIC ramp, deliberately outside the three lineage hues. Batch-mixing
# entropy is a property of the integration, not of a cell type, so it does not use
# the stromal green of Fibroblast/Endothelial/Pericyte. Anchored on
# Okabe-Ito reddish-purple (#CC79A7), the one DS hue no lineage claims.
PURPLE = "#CC79A7"      # DS --qual-8
# The same diagnostic hue as a solid MARK colour (Fig 3h calibration dots):
# PURPLE itself is 3.1:1 on white, marginal for a 1 mm dot, so this is the
# ramp's darker stop (OKLCH L 0.48, C 0.13, h 346), 7.0:1.
DIAG = "#8F3A6D"
CMAP_MIX = LinearSegmentedColormap.from_list(
    "mix", ["#F8EDF3", PURPLE, "#45162F"])

# A LIGHTER single-hue purple, for matrices whose story is where the value is
# ABSENT. CMAP_MIX runs to near-black, so a mostly-complete matrix reads as a
# heavy dark slab and the white gaps have to fight it; this stops at the mid
# hue, so the gaps are the loudest thing on the panel.
CMAP_META = LinearSegmentedColormap.from_list(
    "meta", ["#FCF5F9", "#EBC7DC", PURPLE])

# ------------------------------------------------------------------- geometry
MM = 1 / 25.4
W1 = 89 * MM          # Nature single column
W2 = 183 * MM         # Nature double column
HMAX = 247 * MM       # Nature max height


def use_style():
    """Nature-facing rcParams. Vector text, thin recessive marks."""
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 6,
        # mathtext ($_2$, $^{-6}$) defaults to DejaVu Sans regardless of
        # font.family; "regular" typesets math in the text font.
        "mathtext.default": "regular",
        "axes.labelsize": 6.5,
        "axes.titlesize": 7,
        "xtick.labelsize": 5.5,
        "ytick.labelsize": 5.5,
        "legend.fontsize": 5.5,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": RULE,
        "ytick.color": RULE,
        "axes.edgecolor": RULE,
        "axes.linewidth": STROKE_AXIS,
        "xtick.major.width": STROKE_AXIS,
        "ytick.major.width": STROKE_AXIS,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "grid.color": GRID,
        "grid.linewidth": STROKE_HAIRLINE,
        "lines.linewidth": STROKE_DATA,
        "patch.linewidth": STROKE_HAIRLINE,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        # keep text as text in the PDF
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def panel_label(ax, letter, dx=-0.085, dy=1.06):
    """Lowercase bold panel letter, Nature house style.

    Also stamps the SVG group id for this axes, so the vector export carries a
    named layer per panel (see svg_layers.relayer). Every figure already calls
    this exactly once per panel, which makes it the right place to tag.
    """
    t = ax.text(dx, dy, letter, transform=ax.transAxes,
                fontsize=8, fontweight="bold", va="top", ha="left", color=INK)
    t.set_gid("panel-letter")
    ax.set_gid(f"panel-{letter}")
    return t


def despine(ax, keep=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in keep)


def on_color(bg):
    """Ink or paper, whichever is readable on `bg`.

    The lineage ramps run from near-black to very light (Mast is IMMUNE[4],
    #BDDAEB), so a hardcoded white label is invisible at the light end. Uses
    relative luminance with the sRGB transfer function, not a naive mean.
    """
    r, g, b = to_rgb(bg)

    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    L = 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b)
    return INK if L > 0.42 else "#FFFFFF"


def light(color, f=0.5):
    """Blend toward white -- for backdrop layers behind a highlighted series.

    Returns a HEX string, not an (r, g, b) tuple. Libraries that accept either a
    single colour or a per-item sequence (Marsilea, seaborn) read a 3-tuple as
    three values and broadcast it, so a 12-row track silently became 36 values.
    A hex string is unambiguous everywhere matplotlib accepts a colour.
    """
    r, g, b = to_rgb(color)
    return to_hex((r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f))


import os
from pathlib import Path

try:
    from scforge import archives as _archives, release_tables as _rt
except ModuleNotFoundError:          # run from a plain checkout (python figures/fig3_atlas.py), scforge not installed
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scforge import archives as _archives, release_tables as _rt

# --------------------------------------------------------------------- inputs
# Every input of the figure scripts comes from one of these environment variables (README.md,
# section "Figures"); a missing one stops the script with the variable's name.
#
#   HNSCOPE_RELEASE_DIR   the release record root as downloaded: the directory that directly holds
#                         metadata/ and atlas/
#   HNSCOPE_INPUTS_DIR    the hosted inputs (scripts/fetch_inputs.py): code_inputs/ (validation statistics,
#                         Numbat outputs, figure artwork) and per_sample/ (per-sample archives). In the release
#                         record this is the same directory as HNSCOPE_RELEASE_DIR.
#   HNSCOPE_CACHE_DIR     the per-figure caches built by extract_*.py / compute_*.py
#   HNSCOPE_OUT_DIR       where the Figure{N}_* files are written
# Optional: HNSCOPE_METADATA_DIR (metadata tables, default $HNSCOPE_RELEASE_DIR/metadata),
# HNSCOPE_VALIDATION_STATS_DIR (default $HNSCOPE_INPUTS_DIR/code_inputs/validation_stats; point it at
# <out>/validation/stats of validation/run_validation.sh to draw from your own run).
README_SECTION = "Figures"


def _env_dir(var: str, what: str) -> Path:
    value = (os.environ.get(var) or "").strip()
    if not value:
        raise RuntimeError(f"environment variable {var} is not set: it names {what} "
                           f"(see README.md, section '{README_SECTION}')")
    return Path(value)


def release_dir() -> Path:
    """$HNSCOPE_RELEASE_DIR, the release record root (the directory that holds metadata/ and atlas/)."""
    return _env_dir("HNSCOPE_RELEASE_DIR", "the release record root, the directory that holds metadata/ and atlas/")


def inputs_dir() -> Path:
    """$HNSCOPE_INPUTS_DIR, where scripts/fetch_inputs.py put the hosted inputs."""
    return _env_dir("HNSCOPE_INPUTS_DIR", "the directory of hosted inputs (scripts/fetch_inputs.py --dest)")


def cache_dir() -> Path:
    """$HNSCOPE_CACHE_DIR, created."""
    d = _env_dir("HNSCOPE_CACHE_DIR", "the directory of figure caches (extract_*.py and compute_*.py write it)")
    d.mkdir(parents=True, exist_ok=True)
    return d


def out_dir() -> Path:
    """$HNSCOPE_OUT_DIR, created."""
    d = _env_dir("HNSCOPE_OUT_DIR", "the directory the figures are written to")
    d.mkdir(parents=True, exist_ok=True)
    return d


def input_file(relpath: str) -> Path:
    """A hosted input, $HNSCOPE_INPUTS_DIR/<relpath>; it must exist."""
    path = inputs_dir() / relpath
    if not path.exists():
        raise FileNotFoundError(f"hosted input {relpath} not found at {path}: run "
                                f"`python scripts/fetch_inputs.py --dest $HNSCOPE_INPUTS_DIR` "
                                f"(see README.md, section '{README_SECTION}')")
    return path


def stats_dir() -> Path:
    """The Technical Validation statistics the figures read: $HNSCOPE_VALIDATION_STATS_DIR, else $HNSCOPE_INPUTS_DIR/code_inputs/validation_stats."""
    chosen = (os.environ.get("HNSCOPE_VALIDATION_STATS_DIR") or "").strip()
    return Path(chosen) if chosen else input_file("code_inputs/validation_stats")


def atlas_path() -> Path:
    """The deposited atlas, $HNSCOPE_RELEASE_DIR/atlas/final_atlas.h5ad."""
    return release_dir() / "atlas" / "final_atlas.h5ad"


def stage_dir(stage: str) -> Path:
    """``$HNSCOPE_RELEASE_DIR/atlas/<stage>``: the directory when it is there, else the contents of the
    archive ``<stage>.tar.*`` next to it, unpacked once into ``$HNSCOPE_CACHE_DIR/atlas/<stage>``."""
    base = release_dir() / "atlas"
    if (base / stage).is_dir():
        return base / stage
    archives = _archives.find_archives(base, stage)
    if not archives:
        raise FileNotFoundError(f"neither {base / stage} nor an archive {base / stage}.tar.* exists (the release record holds "
                                f"one archive per stage; see README.md, section '{README_SECTION}')")
    _archives.extract(archives, cache_dir() / "atlas" / stage, select=lambda n: n.startswith(stage + "/"), strip=1)
    return cache_dir() / "atlas" / stage


def hpv_quant_dir() -> Path:
    """Directory of the per-cell viral UMI tables ``<sample_id>_hpv_quant.csv`` of every library: the ``*_hpv_quant.csv`` members of
    ``$HNSCOPE_INPUTS_DIR/per_sample/*.tar*``, unpacked once into ``$HNSCOPE_CACHE_DIR/hpv_quantification`` (the archives are read in parallel; xz archives take minutes)."""
    src = inputs_dir() / "per_sample"
    archives = sorted(p for p in src.glob("*.tar*") if p.is_file()) if src.is_dir() else []
    if not archives:
        raise FileNotFoundError(f"no per-sample archives in {src}: the release record holds them as per_sample/<study>.tar.xz "
                                f"(`python scripts/fetch_inputs.py --dest $HNSCOPE_INPUTS_DIR --only fig4`)")
    return _archives.extract(archives, cache_dir() / "hpv_quantification", select=lambda n: n.endswith("_hpv_quant.csv"), flatten=True,
                              workers=min(8, os.cpu_count() or 1))


def meta_dir() -> Path:
    """The release metadata tables (metadata.tsv, metadata_master_full.tsv, study_summary.tsv,
    hpv_expression_concordance.tsv): $HNSCOPE_METADATA_DIR, else $HNSCOPE_RELEASE_DIR/metadata.
    scforge.release_tables is the one resolver of the release layout; a directory without the tables is refused."""
    try:
        return _rt.assert_tables(_rt.metadata_dir())
    except _rt.MetadataTablesError as e:
        raise RuntimeError(f"{e} (see README.md, section '{README_SECTION}')") from None


_META_DIR = None


def __getattr__(name):
    """``S.META_DIR`` is :func:`meta_dir`, resolved on first use so that importing this module needs no environment."""
    global _META_DIR
    if name == "META_DIR":
        if _META_DIR is None:
            _META_DIR = meta_dir()
        return _META_DIR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: Global text scale applied once per figure by scale_text(). HNSCOPE_FONT_SCALE overrides
#: it (1.0 reproduces the unscaled render). Bold panel letters (gid "panel-letter", 8 pt,
#: Nature house size) are never scaled.
FONT_SCALE = float(os.environ.get("HNSCOPE_FONT_SCALE", "1.10"))


def scale_text(fig, k=None):
    """Multiply every text artist's size by `k` (default FONT_SCALE), once per figure.

    ~200 literal fontsize= values live in the figure scripts, so the scale is applied
    post hoc to the finished figure. fig.findobj covers sub-figures, legends, Marsilea
    boards and tick labels. The figure is drawn first so every tick (and its label
    Text) exists before scaling; each axis' stored tick-label size is scaled as well so a
    tick created at a later draw would not come out at the unscaled size.
    Idempotent: a flag on the figure makes a second call a no-op.
    """
    import matplotlib.text as mtext
    from matplotlib.font_manager import FontProperties
    k = FONT_SCALE if k is None else k
    if getattr(fig, "_hnscope_text_scaled", False):
        return 0
    fig._hnscope_text_scaled = True
    if k == 1.0:
        return 0
    fig.canvas.draw()
    n = 0
    seen = set()          # findobj reaches some Text twice (legendkit legends via two parents): scale each once
    for t in fig.findobj(mtext.Text):
        if id(t) in seen:
            continue
        seen.add(id(t))
        if t.get_gid() == "panel-letter" or not t.get_text():
            continue
        t.set_fontsize(t.get_fontsize() * k)
        n += 1
    for ax in fig.findobj(mpl.axes.Axes):
        for axis, name in ((ax.xaxis, "xtick"), (ax.yaxis, "ytick")):
            for kw in (getattr(axis, "_major_tick_kw", None), getattr(axis, "_minor_tick_kw", None)):
                if kw is None:
                    continue
                base = kw.get("labelsize", mpl.rcParams[f"{name}.labelsize"])
                kw["labelsize"] = FontProperties(size=base).get_size_in_points() * k
    print(f"  scale_text: x{k:g} on {n} text artists (panel letters kept at 8 pt)")
    return n


def _dump_text_extents(fig, path):
    """HNSCOPE_TEXT_DUMP=<dir>: write window extents (mm) of every visible text and of
    every axes, for collision checks."""
    d = os.environ.get("HNSCOPE_TEXT_DUMP")
    if not d:
        return
    import json
    import matplotlib.text as mtext
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    k = 25.4 / fig.dpi
    axes = [a for a in fig.findobj(mpl.axes.Axes)]
    aid = {id(a): i for i, a in enumerate(axes)}
    texts = []
    for t in fig.findobj(mtext.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if not (bb.width > 0 and bb.height > 0):
            continue
        texts.append(dict(s=t.get_text(), x0=bb.x0 * k, y0=bb.y0 * k, x1=bb.x1 * k, y1=bb.y1 * k,
                          fs=t.get_fontsize(), gid=t.get_gid() or "",
                          ax=aid.get(id(t.axes), -1) if t.axes is not None else -1))
    axr = []
    for i, a in enumerate(axes):
        if not a.get_visible():
            continue
        bb = a.get_window_extent(r)
        axr.append(dict(i=i, x0=bb.x0 * k, y0=bb.y0 * k, x1=bb.x1 * k, y1=bb.y1 * k,
                        gid=a.get_gid() or "", frame=bool(a.axison and a.get_frame_on())))
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, os.path.basename(path) + ".json"), "w") as f:
        json.dump(dict(texts=texts, axes=axr, w=fig.get_figwidth() * 25.4, h=fig.get_figheight() * 25.4), f)


def save(fig, path, dpi=600, title=None):
    """Emit the vector masters (PDF + layered SVG) and a raster proof.

    The SVG is the editable master: text stays as <text> (svg.fonttype='none'),
    dense scatter layers stay rasterised, and svg_layers rewrites the flat
    matplotlib tree into one named layer per panel.
    """
    # dpi applies to RASTERISED artists inside a vector file too, so the PDF and SVG
    # carry their rasterised scatter layers at the same dpi as the PNG.
    # HNSCOPE_DRAFT=1 -> PNG only at 200 dpi. Each savefig re-rasterises every
    # rasterised layer, so writing PDF+SVG+PNG at 600 dpi pays the 1.55M-point
    # UMAP cost three times (~3 min per figure). Draft mode is ~6x faster; the full
    # three-format write is the default.
    scale_text(fig)          # no-op if page_fit.fit_width() already did it
    _dump_text_extents(fig, path)
    draft = os.environ.get("HNSCOPE_DRAFT") == "1"
    if draft:
        fig.savefig(f"{path}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
        plt.close(fig)
        print("  DRAFT: png only @200 dpi")
        return f"{path}.png"

    kw = dict(bbox_inches="tight", pad_inches=0.02, dpi=dpi)
    fig.savefig(f"{path}.pdf", **kw)
    fig.savefig(f"{path}.svg", **kw)
    fig.savefig(f"{path}.png", **kw)
    plt.close(fig)

    from svg_layers import relayer
    _, n = relayer(f"{path}.svg", title=title)
    print(f"  svg: {n} panel layers")
    return f"{path}.pdf"

# ============================================================== Marsilea glue
# Marsilea (Genome Biology 2025) is the matplotlib-native answer to
# ComplexHeatmap: annotated heatmaps, oncoprints, UpSet, dot plots, composed
# declaratively. Two things stand between it and a multi-panel figure, and both
# are fixed here once rather than in every figure that uses it.

def enable_marsilea():
    """Let a Marsilea layout render into ONE cell of an existing figure.

    Marsilea sizes the canvas it owns via Figure.set_size_inches(), which a
    SubFigure does not have. The shim alone is not enough, though: with the
    setter neutered, the layout still places its axes as if the canvas HAD
    become the size it asked for, so the board overflows its cell. The size has
    to be pushed the other way -- see render_in().
    """
    from matplotlib.figure import SubFigure
    if not hasattr(SubFigure, "set_size_inches"):
        SubFigure.set_size_inches = lambda self, *a, **k: None
        SubFigure.get_size_inches = lambda self: (
            __import__("numpy").asarray(self.bbox.size, float) / self.dpi)


def render_in(board, sub, base=4.6):
    """Render a Marsilea board to exactly fill the SubFigure `sub`.

    Marsilea computes its own natural size from its track sizes and then
    resizes the figure to match -- fine when it owns the figure, wrong when it
    owns one cell of ours. `is_composite` is its documented hook for the
    embedded case: the parent pushes the size down and the layout fits itself
    to that instead of imposing its own. Without this the board lays out to its
    natural size and paints across the rest of the page.
    """
    w, h = sub.bbox.size / sub.dpi
    board.layout.is_composite = True
    board.layout.set_figsize((w, h))
    board.render(sub)
    tame(sub, base=base)
    return board


def tame(sub, base=4.6, cap=5.4):
    """Bring a rendered Marsilea sub-layout into this figure's type scale.

    Marsilea draws its legends through legendkit, which sets its own font sizes
    and does not read our rcParams -- legend titles arrive at ~16 pt beside
    4.6 pt panels. Chasing that through every *_kws is brittle (several of them
    forward unknown keys straight to ax.bar()), so it is clamped after render:
    nothing in the sub-layout may exceed `cap`, and axis furniture is set to
    `base`.
    """
    import matplotlib.text as mtext
    for ax in sub.axes:
        ax.tick_params(labelsize=base, length=1.5, width=STROKE_AXIS)
        for spine in ax.spines.values():
            spine.set_linewidth(STROKE_AXIS)
        for lab in (ax.xaxis.label, ax.yaxis.label):
            if lab.get_text():
                lab.set_fontsize(base)
                lab.set_color(INK)
    for t in sub.findobj(mtext.Text):
        if t.get_gid() == "panel-letter":     # panel letters stay at 8 pt
            continue
        if t.get_fontsize() > cap:
            t.set_fontsize(cap)


def subfig_at(fig, left, bottom, right, top):
    """A SubFigure occupying an exact rectangle of `fig`, in figure fractions.

    Figure.add_subfigure(spec) IGNORES its GridSpec's left/right/top/bottom
    margins -- it honours only the cell's fractional position within the grid,
    treating the grid as spanning the whole canvas. So a 1x1 GridSpec with tight
    margins yields a SubFigure covering the entire figure, and two of them land
    on top of each other.

    The region is therefore expressed as ratios instead of margins: a full-bleed 3x3 grid whose middle cell IS the target
    rectangle. Then the cell position alone carries the geometry.
    """
    from matplotlib.gridspec import GridSpec
    eps = 1e-4
    gs = GridSpec(3, 3, figure=fig, left=0, right=1, top=1, bottom=0,
                  wspace=0, hspace=0,
                  width_ratios=[max(left, eps), right - left,
                                max(1 - right, eps)],
                  height_ratios=[max(1 - top, eps), top - bottom,
                                 max(bottom, eps)])
    return fig.add_subfigure(gs[1, 1])


def marsilea_cell(fig, rect, letter, dx=0.0, dy=1.0):
    """A SubFigure on `rect` = (left, bottom, right, top), panel-lettered.

    svg_layers keys off a gid of the form 'panel-<letter>' on ONE artist, so the
    letter text carries it -- a Marsilea board owns many axes and none of them
    is 'the' panel axes.
    """
    sub = subfig_at(fig, *rect)
    t = sub.text(dx, dy, letter, fontsize=8, fontweight="bold",
                 va="top", ha="left", color=INK)
    t.set_gid("panel-letter")
    sub.set_gid(f"panel-{letter}")
    return sub
