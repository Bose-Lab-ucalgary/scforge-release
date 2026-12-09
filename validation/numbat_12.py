"""
Numbat CNV inference + malignant-cell calling on the 12-sample validation panel.

Numbat (Gao et al. 2023, Nat Biotechnol) combines allele-specific copy-number signal (SNP pileup from the
Cell Ranger BAM + population phasing via Eagle2 / 1000G) with expression dosage to infer per-cell
copy-number profiles and classify each cell as aneuploid (CNV-bearing) vs diploid. The cell-type classifiers (workflows/downstream.nf, bin/08_annotate.py,
bin/09_consensus.py) describe the NORMAL compartments; Numbat decides malignancy on top of them, and only
within the epithelial compartment. The panel is the 12 epithelial-rich samples listed in
assets/numbat_validation_samples.txt (one SLURM array task per sample: --index N).

EVERYTHING numbat runs ENTIRELY inside the prebuilt apptainer image
(``--sif``, the Numbat image; it is not part of this repository: containers/numbat.def builds it, see containers/README.md and docs/validation.md): the numbat R package, cellsnp-lite, Eagle2,
samtools, and the bundled references (``/data/1000G_hg38``,
``/data/genome1K.phase3.SNP_AF5e2.chr1toX.hg38.vcf``, and the Eagle genetic map
``/Eagle_v2.4.1/tables/genetic_map_hg38_withX.txt.gz``). No host installs. The
sif mounts the host ``$HOME`` so we ALWAYS invoke with ``--cleanenv`` to avoid
sourcing the host ``.bashrc`` (conda/cargo noise), and bind-mount work paths
with ``-B``.

Per-sample stages:

  1. Pileup + phase (sif, slow -> sbatch with cores + hours):
        Rscript /numbat/inst/bin/pileup_and_phase.R
            --label <s> --samples <s> --bams <bam> --barcodes <barcodes>
            --outdir <out> --gmap <eagle map> --snpvcf <vcf>
            --paneldir /data/1000G_hg38 --ncores N
     -> <s>_allele_counts.tsv.gz  (df_allele)

  2. count_mat: gene x cell integer UMI matrix from the CR filtered matrix.

  3. Expression reference (PRINCIPLED INTERNAL baseline): select THIS dataset's
     non-malignant cells (immune + stromal, from the compartment call in obs)
     and aggregate them into a diploid reference. Falls back to numbat's built-in
     ref_hca only if too few internal normal cells exist. Internal normals avoid
     cross-dataset batch effects.

  4. run_numbat(count_mat, ref, df_allele, genome="hg38", gamma=20, ...) (sif)
     -> CNV segments + per-cell posteriors.

  5. Malignant call: classify each cell aneuploid vs diploid from numbat's
     consensus, then integrate with the compartment call into ``malignant_call``
     ("malignant" if epithelial AND aneuploid; "normal_epithelial" if epithelial
     AND diploid; otherwise the compartment label -- a non-epithelial cell is
     never relabelled malignant).

Inputs
------
  --atlas           the atlas h5ad (default: the released atlas under $HNSCOPE_RELEASE_DIR); sliced to one sample
  --cellranger-dir  directory with <sample>/outs/{possorted_genome_bam.bam(.bai),filtered_feature_bc_matrix/barcodes.tsv.gz}
                    (default: $HNSCOPE_INPUTS_DIR/cellranger, the layout of the upstream workflow's cellranger/ output)
  --sif             the Numbat apptainer image (required; never committed)

Outputs (under <out-dir>/validation/)
-------
  numbat_out/<sample>.cnv.h5ad       the sample's cells; obs += cnv_aneuploid, malignant_call   (read by v3_tropism.py,
                                     append_validation_obs.py, build_validation_report.py and figures/extract_cnv_cells.py)
  numbat_work/pileup/<s>/<s>_allele_counts.tsv.gz        numbat pileup artifact
  numbat_work/numbat/<s>/                                numbat run dir; report/stats/{cnv_malignant_summary,cnv_per_cell,
                                                         cnv_segments}.csv, cnv_run_info.json for this sample
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.sparse import issparse

from scforge import validation_io as vio
from scforge.config import COARSE_UNKNOWN
from scforge.utils import ensure_dirs, get_logger, get_software_versions, save_h5ad, to_h5ad_safe_str

try:
    from scforge.figure_utils import save_json, save_stats
except Exception:  # pragma: no cover - figure_utils import is non-essential to logic
    save_json = save_stats = None  # type: ignore

LOG = get_logger("numbat_12")
SAMPLES_TXT = Path(__file__).resolve().parents[1] / "assets" / "numbat_validation_samples.txt"


# ============================================================================
# CONSTANTS -- in-sif bundled reference paths
# ============================================================================
SIF_PILEUP_SCRIPT = "/numbat/inst/bin/pileup_and_phase.R"
SIF_GMAP_HG38 = "/Eagle_v2.4.1/tables/genetic_map_hg38_withX.txt.gz"
SIF_SNPVCF = "/data/genome1K.phase3.SNP_AF5e2.chr1toX.hg38.vcf"
SIF_PANELDIR = "/data/1000G_hg38"

# Coarse compartment label semantics. Numbat decides malignancy ONLY within the
# epithelial compartment; immune/stromal cells keep their compartment identity.
EPITHELIAL_LABELS = {"Epithelial", "Epithelial_Tumor"}

# Default minimum internal non-malignant cells required to build an internal
# diploid reference; below this we fall back to numbat's built-in ref_hca.
DEFAULT_MIN_NORMAL_CELLS = 50

MALIGNANT = "malignant"
NORMAL_EPITHELIAL = "normal_epithelial"


# ============================================================================
# PURE LOGIC (unit-tested without running numbat / apptainer)
# ============================================================================

def raw_cr_barcode(name: str) -> str:
    """Recover the raw Cell Ranger barcode from a (possibly make_unique-mangled) name.

    `merge_samples()` calls `obs_names_make_unique()`, which appends a `-<int>` to
    cross-sample barcode collisions: the original CR barcode `AAAC...-1` becomes
    `AAAC...-1-1` (2nd occurrence), `-1-2` (3rd), etc. numbat's pileup keys cells by
    the RAW `barcodes.tsv.gz` (`AAAC...-1`), so count_mat/cell_annot must use the raw
    barcode or numbat finds ~0 overlapping cells (silent empty CNV). Strip make_unique
    suffix(es) (`-<int>` following the original `-<int>` gem suffix); leave a plain
    `AAAC...-1` untouched. (10x single-gem convention: barcodes end in `-1`.) Applied
    repeatedly so a hypothetical double-mangle (`-1-1-1`, if a 2nd cohort concat were ever
    added) also resolves to the raw barcode.
    """
    prev, cur = None, str(name)
    while cur != prev:
        prev, cur = cur, re.sub(r"^(.+-\d+)-\d+$", r"\1", cur)
    return cur


def extract_count_mat(adata, cell_ids: list | None = None) -> pd.DataFrame:
    """Gene x cell integer UMI matrix for numbat ``count_mat``.

    Numbat expects RAW integer counts with genes as rows and cells as columns.
    Prefer the ``counts`` layer (the canonical raw counts of the atlas);
    fall back to ``X`` when no counts layer exists (e.g. a freshly-loaded CR
    matrix where X is still raw). Values are rounded to integers.

    ``cell_ids`` (the RAW CR barcodes, de-mangled from obs_names) override the column
    labels so they match numbat's pileup barcodes; default falls back to obs_names.
    """
    if "counts" in getattr(adata, "layers", {}):
        mat = adata.layers["counts"]
    else:
        mat = adata.X
    if issparse(mat):
        dense = np.asarray(mat.todense())
    else:
        dense = np.asarray(mat)
    # AnnData is cell x gene; numbat wants gene x cell.
    dense = dense.T
    dense = np.rint(dense).astype(int)
    return pd.DataFrame(
        dense,
        index=list(adata.var_names),                       # genes
        columns=list(cell_ids) if cell_ids is not None else list(adata.obs_names),  # cells
    )


def is_epithelial_compartment(compartment: pd.Series) -> pd.Series:
    """Boolean Series: is each coarse compartment label epithelial?"""
    s = pd.Series(compartment).astype(object)
    return s.isin(EPITHELIAL_LABELS)


def select_normal_reference_cells(
    compartment: pd.Series,
    min_normal_cells: int = DEFAULT_MIN_NORMAL_CELLS,
) -> tuple[pd.Series, bool]:
    """Select THIS dataset's non-malignant cells for the diploid reference.

    Internal normals = immune + stromal cells: every cell whose compartment call
    is non-epithelial AND not Unknown (Unknown cells may be ambiguous /
    low-quality and could contain malignant cells). Epithelial cells are excluded
    because they are the candidates for malignancy.

    Returns ``(mask, used_fallback)``:
      * ``mask`` -- boolean Series, True for cells to use as the internal ref.
      * ``used_fallback`` -- True when fewer than ``min_normal_cells`` internal
        normals exist; the caller then uses numbat's built-in ref_hca and the
        returned mask is all-False.
    """
    comp = pd.Series(compartment).astype(object).reset_index(drop=True)
    epi = is_epithelial_compartment(comp).to_numpy()
    unknown = comp.isin({COARSE_UNKNOWN, "Unknown", "Unresolved", "nan", "None"}).to_numpy()
    mask = pd.Series(~epi & ~unknown, index=comp.index)
    if int(mask.sum()) < int(min_normal_cells):
        return pd.Series(np.zeros(len(comp), dtype=bool), index=comp.index), True
    return mask, False


def build_cell_annot(
    barcodes: pd.Index | list,
    normal_mask: pd.Series,
) -> pd.DataFrame:
    """``cell_annot`` DataFrame for numbat ``aggregate_counts``.

    Reference (internal-normal) cells are grouped as ``"ref"``; all other cells
    are the query group ``"obs"``. Two columns: ``cell`` and ``group``.
    """
    barcodes = list(barcodes)
    mask = np.asarray(normal_mask, dtype=bool)
    group = np.where(mask, "ref", "obs")
    return pd.DataFrame({"cell": barcodes, "group": group})


def integrate_malignant_call(
    compartment: pd.Series,
    aneuploid: pd.Series,
) -> pd.Series:
    """Integrate numbat aneuploidy with the compartment call into a final label.

    Precedence (numbat is authoritative ONLY within the epithelial compartment):
      * epithelial AND aneuploid  -> "malignant"
      * epithelial AND diploid    -> "normal_epithelial"
      * non-epithelial            -> the compartment label, unchanged
                                      (an immune/stromal cell numbat flags
                                      aneuploid is NOT relabelled malignant --
                                      compartment identity wins)

    ``aneuploid`` may contain NaN for cells numbat could not classify; those are
    treated as diploid (conservative: no malignant call without positive CNV
    evidence). Returns an object Series aligned to ``compartment``.
    """
    # Keep the (barcode) index: the downstream `.reindex(adata.obs_names)` needs it.
    # Align aneuploidy to the compartment index explicitly.
    comp = pd.Series(compartment).astype(object)
    aneu = pd.Series(aneuploid).reindex(comp.index)
    aneu_bool = aneu.apply(lambda x: bool(x) if pd.notna(x) else False).to_numpy()
    epi = is_epithelial_compartment(comp).to_numpy()

    out = comp.copy()
    out[epi & aneu_bool] = MALIGNANT
    out[epi & ~aneu_bool] = NORMAL_EPITHELIAL
    # non-epithelial cells keep their compartment label (already in `out`).
    return pd.Series(out.values, index=comp.index, name="malignant_call")


def subset_to_sample(adata, sample: str):
    """Subset a cohort AnnData to a single sample by the ``sample_id`` obs column.

    Numbat runs per-sample (its allele counts + reference are sample-specific), so
    the cohort consensus object must be sliced to the sample whose BAM we pile up.
    If there is no ``sample_id`` column (e.g. a per-sample object was already
    passed), the object is returned unchanged.
    """
    if "sample_id" not in adata.obs.columns:
        return adata
    mask = adata.obs["sample_id"].astype(str).to_numpy() == str(sample)
    sub = adata[mask]
    return sub.to_memory() if adata.isbacked else sub.copy()


def panel_samples(path: Path | str | None = None) -> list[str]:
    """The sample ids of the validation panel, in array order (assets/numbat_validation_samples.txt, one id per line)."""
    lines = Path(path or SAMPLES_TXT).read_text().splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def sample_for_index(index: int, path: Path | str | None = None) -> str:
    """The sample of 1-based array position ``index`` (``$SLURM_ARRAY_TASK_ID``)."""
    ids = panel_samples(path)
    if not 1 <= int(index) <= len(ids):
        raise ValueError(f"index {index} is outside the panel: it runs from 1 to {len(ids)}")
    return ids[int(index) - 1]


def load_sample(atlas: Path | str, sample: str):
    """The cells of one sample, in memory. The atlas is opened backed, so only the sample's rows are read."""
    backed = sc.read_h5ad(atlas, backed="r")
    try:
        if "sample_id" not in backed.obs.columns:
            raise SystemExit(f"{atlas} has no sample_id column in obs")
        sub = subset_to_sample(backed, sample)
        if sub.n_obs == 0:
            raise SystemExit(f"No cells for sample {sample} in {atlas}")
        return sub
    finally:
        backed.file.close()


def resolve_inputs(cellranger_dir: Path | str, sample: str) -> tuple[Path, Path]:
    """``(BAM, barcodes.tsv.gz)`` of one sample under ``<cellranger_dir>/<sample>/outs``."""
    outs = Path(cellranger_dir) / sample / "outs"
    bam = outs / "possorted_genome_bam.bam"
    if not bam.is_file():
        raise FileNotFoundError(f"missing BAM {bam}")
    bc = outs / "filtered_feature_bc_matrix" / "barcodes.tsv.gz"
    if not bc.is_file():
        found = sorted(outs.rglob("barcodes.tsv.gz"))
        if not found:
            raise FileNotFoundError(f"missing barcodes.tsv.gz under {outs}")
        bc = found[0]
    return bam, bc


def build_pileup_command(
    sif: str,
    label: str,
    bam: str,
    barcodes: str,
    outdir: str,
    ncores: int,
    binds: list[str],
    gmap: str = SIF_GMAP_HG38,
    snpvcf: str = SIF_SNPVCF,
    paneldir: str = SIF_PANELDIR,
    pileup_script: str = SIF_PILEUP_SCRIPT,
) -> list[str]:
    """Build the ``apptainer exec --cleanenv -B ... numbat.sif Rscript ...`` command
    for the numbat pileup+phase step. Returns an argv list (no shell quoting needed).

    ``--cleanenv`` MUST precede the sif so the host ``.bashrc`` (conda/cargo) is
    not sourced; each work path in ``binds`` is bind-mounted with ``-B``.
    """
    cmd: list[str] = ["apptainer", "exec", "--cleanenv"]
    for b in binds:
        cmd += ["-B", b]
    cmd += [sif, "Rscript", pileup_script]
    cmd += [
        "--label", label,
        "--samples", label,
        "--bams", bam,
        "--barcodes", barcodes,
        "--outdir", outdir,
        "--gmap", gmap,
        "--snpvcf", snpvcf,
        "--paneldir", paneldir,
        "--ncores", str(ncores),
    ]
    return cmd


def build_numbat_runner_command(
    sif: str,
    runner_r: str,
    binds: list[str],
) -> list[str]:
    """Build the apptainer command that executes an in-sif R runner script which
    calls ``aggregate_counts`` + ``run_numbat``. The runner reads its inputs
    (count_mat, df_allele, cell_annot, out_dir, gamma, ncores) from files staged
    by the Python driver; keeping it a thin wrapper keeps the heavy R call inside
    the sif while the orchestration logic stays testable in Python.
    """
    cmd: list[str] = ["apptainer", "exec", "--cleanenv"]
    for b in binds:
        cmd += ["-B", b]
    cmd += [sif, "Rscript", runner_r]
    return cmd


# ============================================================================
# IN-SIF R RUNNER (written to disk; executed via build_numbat_runner_command)
# ============================================================================

NUMBAT_RUNNER_R = r"""
suppressPackageStartupMessages({
    library(numbat)
    library(data.table)
    library(Matrix)
})
args <- commandArgs(trailingOnly = TRUE)
count_mat_f <- args[1]   # gene x cell integer matrix (tsv.gz, rownames=genes)
allele_f    <- args[2]   # <s>_allele_counts.tsv.gz from pileup_and_phase.R
cell_annot_f<- args[3]   # cols: cell, group ("ref"/"obs"); may be "NONE"
out_dir     <- args[4]
gamma       <- as.numeric(args[5])
ncores      <- as.integer(args[6])

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

count_mat <- as.matrix(read.table(count_mat_f, header = TRUE, row.names = 1,
                                   sep = "\t", check.names = FALSE))
count_mat <- Matrix(count_mat, sparse = TRUE)
df_allele <- fread(allele_f)

if (cell_annot_f != "NONE" && file.exists(cell_annot_f)) {
    cell_annot <- fread(cell_annot_f)
    # Only the internal-normal ("ref") cells form the diploid baseline; restrict
    # the annot to them so aggregate_counts() returns just the reference columns.
    # aggregate_counts(count_mat, annot, normalized=TRUE) returns the normalized
    # expression matrix (gene x group) -- that IS run_numbat's `lambdas_ref`.
    ref_annot <- cell_annot[cell_annot$group == "ref", ]
    lambdas_ref <- aggregate_counts(count_mat, ref_annot, normalized = TRUE)
    message("Using INTERNAL diploid reference: ", nrow(ref_annot), " ref cells.")
    out <- run_numbat(count_mat, lambdas_ref = lambdas_ref, df_allele = df_allele,
                      genome = "hg38", t = 1e-5, ncores = ncores,
                      gamma = gamma, plot = FALSE, out_dir = out_dir)
} else {
    data(ref_hca)  # built-in reference fallback
    message("Using BUILT-IN ref_hca diploid reference (fallback).")
    out <- run_numbat(count_mat, lambdas_ref = ref_hca, df_allele = df_allele,
                      genome = "hg38", t = 1e-5, ncores = ncores,
                      gamma = gamma, plot = FALSE, out_dir = out_dir)
}
message("run_numbat finished; outputs in ", out_dir)
"""


# ============================================================================
# OUTPUT PARSING
# ============================================================================

def parse_numbat_aneuploidy(numbat_out_dir: Path, cell_index: pd.Index) -> pd.Series:
    """Read numbat per-cell output and return a boolean aneuploidy Series.

    Numbat writes ``clone_post_*.tsv`` (per-cell clone posteriors). A cell is
    aneuploid when its most-probable clone is a CNV-bearing (non-normal) clone,
    or -- failing a clone table -- when ``compartment_post`` calls it "tumor".
    Cells absent from numbat's output get NaN (unclassified). The exact column
    set varies by numbat version, so this is defensive.
    """
    out = pd.Series(np.nan, index=cell_index, dtype=object)
    candidates = sorted(Path(numbat_out_dir).glob("clone_post_*.tsv"))
    table = None
    if candidates:
        table = pd.read_csv(candidates[-1], sep="\t")
    else:
        cp = Path(numbat_out_dir) / "joint_post_2.tsv"
        if cp.exists():
            table = pd.read_csv(cp, sep="\t")
    if table is None or "cell" not in table.columns:
        return out
    table = table.set_index("cell")
    # Numbat's OWN normal-vs-tumor cutoff is p_cnv < 0.5 == normal (it uses
    # `clone_post %>% filter(p_cnv < 0.5)` to pick the diploid reference clone),
    # so p_cnv >= 0.5 == aneuploid is the most faithful per-cell call. Fall back
    # to the clone assignment (clone_opt != 1, i.e. not the normal clone) or a
    # compartment posterior when p_cnv is absent (numbat-version dependent).
    if "p_cnv" in table.columns:
        aneu = pd.to_numeric(table["p_cnv"], errors="coerce") >= 0.5
    elif "clone_opt" in table.columns:
        aneu = table["clone_opt"].astype("Int64") != 1
    elif "compartment_opt" in table.columns:
        aneu = table["compartment_opt"].astype(str).str.lower().eq("tumor")
    else:
        return out
    common = cell_index.intersection(table.index)
    out.loc[common] = aneu.reindex(common).astype(object).values
    return out


def _assert_barcode_overlap(cell_ids: list, allele_f: Path) -> None:
    """Fail loud if count_mat barcodes don't overlap numbat's allele-table cells.

    Guards the silent-empty-CNV failure mode (mangled obs_names vs raw pileup
    barcodes): if the count_mat columns share NO cells with the allele table, numbat
    produces an empty/degenerate result and every cell falls to diploid. Better to
    abort with a clear message than emit plausible-looking but empty malignant calls.
    """
    want = set(map(str, cell_ids))
    seen: set[str] = set()
    overlap = 0
    try:
        # Allele tables are SNP×cell long-format (can be huge) -> read the `cell` column
        # in chunks, short-circuit as soon as we confirm overlap, to bound memory at scale.
        for chunk in pd.read_csv(allele_f, sep="\t", usecols=["cell"], chunksize=2_000_000):
            cells = set(chunk["cell"].astype(str).unique())
            seen |= cells
            if want & cells:
                overlap = len(want & seen)
                break
        else:
            overlap = len(want & seen)
    except Exception as exc:  # noqa: BLE001 - non-fatal: skip the check if unreadable
        LOG.warning(f"  barcode-overlap check skipped (could not read {allele_f}: {exc})")
        return
    if overlap == 0:
        raise ValueError(
            f"count_mat barcodes do NOT overlap numbat allele cells "
            f"(0 shared of {len(cell_ids):,} count_mat / {len(seen):,} allele cells seen) "
            f"-> CNV would be silently empty. Barcode-format mismatch (de-mangling vs "
            f"pileup); aborting."
        )
    LOG.info(f"  barcode overlap (count_mat ∩ allele) ≥ {overlap:,} cells")


# ============================================================================
# MAIN
# ============================================================================

def _run(cmd: list[str], cwd: Path | None = None) -> None:
    LOG.info("  $ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Numbat CNV / malignant-cell calling on the validation panel")
    who = parser.add_mutually_exclusive_group()
    who.add_argument("--sample", help="sample id (= numbat label)")
    who.add_argument("--index", type=int, help="1-based position in assets/numbat_validation_samples.txt ($SLURM_ARRAY_TASK_ID)")
    vio.add_io_args(parser)
    parser.add_argument("--allow-any-sample", action="store_true",
                        help="accept a --sample that is not in assets/numbat_validation_samples.txt (the panel is fixed)")
    parser.add_argument("--cellranger-dir", default=None,
                        help="directory with <sample>/outs (default: $HNSCOPE_INPUTS_DIR/cellranger)")
    parser.add_argument("--sif", help="path to the Numbat apptainer image (required)")
    parser.add_argument("--workdir", default=None, help="scratch dir for pileup + numbat outputs (default <out-dir>/validation/numbat_work)")
    parser.add_argument("--ncores", type=int, default=8)
    parser.add_argument("--gamma", type=float, default=20.0)
    parser.add_argument("--compartment-col", default="consensus_coarse",
                        help="obs column with the coarse compartment (default consensus_coarse; auto-detect if empty)")
    parser.add_argument("--min-normal-cells", type=int, default=DEFAULT_MIN_NORMAL_CELLS)
    parser.add_argument("--skip-pileup", action="store_true",
                        help="Reuse an existing <s>_allele_counts.tsv.gz under workdir/pileup")
    args = parser.parse_args(argv)
    if args.sample is None and args.index is None:
        parser.error("give --sample or --index")
    if not args.sif:
        parser.error("--sif is required (the Numbat apptainer image)")
    try:
        sample = args.sample if args.sample is not None else sample_for_index(args.index)
        if sample not in panel_samples() and not args.allow_any_sample:
            raise ValueError(f"{sample} is not in the validation panel ({SAMPLES_TXT.name}); the panel is fixed, "
                             "pass --allow-any-sample to run another sample")
        atlas = vio.atlas_path(args.atlas)
        out_root = vio.out_dir(args.out_dir) / "validation"
        if args.cellranger_dir:
            cellranger_dir = Path(args.cellranger_dir)
        else:
            try:
                cellranger_dir = vio.env_dir(vio.INPUTS_VAR) / "cellranger"
            except vio.MissingInput as e:
                raise vio.MissingInput(f"{e}; or pass --cellranger-dir") from None
        bam_path, barcodes_path = resolve_inputs(cellranger_dir, sample)
    except (vio.MissingInput, ValueError, FileNotFoundError) as e:
        sys.exit(f"error: {e}")

    workdir = Path(args.workdir).resolve() if args.workdir else (out_root / "numbat_work").resolve()
    pileup_dir = workdir / "pileup" / sample
    numbat_dir = workdir / "numbat" / sample
    results_dir = numbat_dir / "report"
    out_h5ad = out_root / "numbat_out" / f"{sample}.cnv.h5ad"
    ensure_dirs(results_dir / "stats", pileup_dir, numbat_dir, out_h5ad.parent)

    LOG.info(f"=== Numbat CNV / malignant calling ({sample}) ===")
    adata = load_sample(atlas, sample)
    LOG.info(f"  {sample}: {adata.n_obs:,} cells x {adata.n_vars:,} genes from {atlas}")

    # --- compartment column ------------------------------------------------
    comp_col = args.compartment_col
    if not comp_col:
        for c in ("consensus_coarse", "marker_coarse", "celltypist_coarse",
                  "coarse", "compartment", "consensus_label"):
            if c in adata.obs.columns:
                comp_col = c
                break
    if not comp_col or comp_col not in adata.obs.columns:
        LOG.warning("  No compartment column found in obs; treating all cells as Unknown")
        compartment = pd.Series(COARSE_UNKNOWN, index=adata.obs_names)
    else:
        LOG.info(f"  Compartment column: {comp_col}")
        compartment = pd.Series(adata.obs[comp_col].astype(object).values, index=adata.obs_names)

    # --- 1. pileup + phase (inside sif) ------------------------------------
    bam = str(bam_path.resolve())
    barcodes = str(barcodes_path.resolve())
    allele_f = pileup_dir / f"{sample}_allele_counts.tsv.gz"
    binds = sorted({str(Path(bam).parent), str(Path(barcodes).parent), str(workdir)})
    if args.skip_pileup and allele_f.exists():
        LOG.info(f"  Reusing existing allele counts: {allele_f}")
    else:
        pileup_cmd = build_pileup_command(
            sif=args.sif, label=sample, bam=bam, barcodes=barcodes,
            outdir=str(pileup_dir), ncores=args.ncores, binds=binds,
        )
        _run(pileup_cmd)
    if not allele_f.exists():
        raise FileNotFoundError(
            f"Pileup did not produce {allele_f}; cannot continue. "
            "Check the sif log for pileup_and_phase.R errors."
        )

    # --- 2. count_mat (de-mangled raw CR barcodes to match numbat pileup) ---
    raw_bc = [raw_cr_barcode(n) for n in adata.obs_names]
    if len(set(raw_bc)) != len(raw_bc):
        raise ValueError(
            "Raw CR barcodes not unique within this sample after de-mangling the "
            "obs_names_make_unique suffix — the 10x single-gem '-1' assumption does not "
            "hold here. Aborting to avoid silent barcode mismatches with numbat."
        )
    count_mat = extract_count_mat(adata, cell_ids=raw_bc)
    count_mat_f = numbat_dir / "count_mat.tsv.gz"
    count_mat.to_csv(count_mat_f, sep="\t")
    # Fail loud if count_mat cells don't overlap numbat's allele cells (mangled
    # obs_names vs raw pileup barcodes would silently yield an empty CNV).
    _assert_barcode_overlap(raw_bc, allele_f)

    # --- 3. internal diploid reference -------------------------------------
    normal_mask, used_fallback = select_normal_reference_cells(
        compartment, min_normal_cells=args.min_normal_cells
    )
    n_ref = int(normal_mask.sum())
    if used_fallback:
        LOG.info(f"  Internal normals < {args.min_normal_cells} -> FALLBACK to built-in ref_hca")
        cell_annot_f = "NONE"
    else:
        LOG.info(f"  Internal diploid reference: {n_ref:,} non-malignant (immune+stromal) cells")
        cell_annot = build_cell_annot(raw_bc, normal_mask)
        cell_annot_path = numbat_dir / "cell_annot.tsv"
        cell_annot.to_csv(cell_annot_path, sep="\t", index=False)
        cell_annot_f = str(cell_annot_path)

    # --- 4. run_numbat (inside sif) ----------------------------------------
    runner_r = numbat_dir / "run_numbat.R"
    runner_r.write_text(NUMBAT_RUNNER_R)
    numbat_cmd = build_numbat_runner_command(args.sif, str(runner_r), binds=[str(workdir)])
    numbat_cmd += [str(count_mat_f), str(allele_f), cell_annot_f,
                   str(numbat_dir), str(args.gamma), str(args.ncores)]
    _run(numbat_cmd)

    # --- 5. malignant call -------------------------------------------------
    # numbat output is keyed by the RAW barcodes (count_mat columns). Parse on raw_bc,
    # then map back to obs_names (raw_bc[i] <-> adata.obs_names[i], positionally aligned).
    aneuploid_raw = parse_numbat_aneuploidy(numbat_dir, pd.Index(raw_bc))
    aneuploid = pd.Series(aneuploid_raw.values, index=adata.obs_names)
    adata.obs["cnv_aneuploid"] = aneuploid.apply(
        lambda x: bool(x) if pd.notna(x) else False
    ).values
    malignant_call = integrate_malignant_call(compartment, aneuploid)
    # h5ad-safe: any cell not covered -> "unknown"; uniform str (object+NaN crashes h5py).
    adata.obs["malignant_call"] = to_h5ad_safe_str(
        malignant_call.reindex(adata.obs_names), fill="unknown"
    ).values

    n_malignant = int((adata.obs["malignant_call"] == MALIGNANT).sum())
    n_normal_epi = int((adata.obs["malignant_call"] == NORMAL_EPITHELIAL).sum())
    LOG.info(f"  malignant={n_malignant:,}  normal_epithelial={n_normal_epi:,}  "
             f"aneuploid={int(adata.obs['cnv_aneuploid'].sum()):,}")

    # --- stats -------------------------------------------------------------
    summary = adata.obs["malignant_call"].value_counts().reset_index()
    summary.columns = ["malignant_call", "n_cells"]
    summary["pct_of_total"] = 100.0 * summary["n_cells"] / max(adata.n_obs, 1)
    per_cell = adata.obs[["cnv_aneuploid", "malignant_call"]].copy()
    per_cell[comp_col or "compartment"] = compartment.reindex(adata.obs_names).values

    seg_path = numbat_dir / "segs_consensus_2.tsv"
    segments = pd.read_csv(seg_path, sep="\t") if seg_path.exists() else pd.DataFrame()

    if save_stats is not None:
        save_stats(summary.set_index("malignant_call"), results_dir, "cnv_malignant_summary")
        save_stats(per_cell, results_dir, "cnv_per_cell")
        if not segments.empty:
            save_stats(segments, results_dir, "cnv_segments")
    if save_json is not None:
        save_json({
            "sample": sample,
            "n_cells": int(adata.n_obs),
            "used_builtin_reference_fallback": bool(used_fallback),
            "n_internal_reference_cells": n_ref,
            "n_malignant": n_malignant,
            "n_normal_epithelial": n_normal_epi,
            "n_aneuploid": int(adata.obs["cnv_aneuploid"].sum()),
            "gamma": args.gamma,
            "software": get_software_versions(),
        }, results_dir, "cnv_run_info")

    save_h5ad(adata, out_h5ad, LOG)
    LOG.info("=== Numbat panel sample complete ===")


if __name__ == "__main__":
    main()
