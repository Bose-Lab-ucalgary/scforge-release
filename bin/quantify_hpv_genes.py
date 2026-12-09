#!/usr/bin/env python3
"""quantify_hpv_genes.py — overlap-aware HPV per-gene UMI quantifier.

For each chrHPV* contig in the GTF, scan reads via pysam region fetch,
extract CB (cell barcode) and UB (UMI) tags, and assign each (CB, UB) UMI
to ALL overlapping HPV gene intervals ("-O" semantics, same as featureCounts
-O / htseq-count --nonunique=all). UMIs are deduplicated per (cell, gene).

Why custom (not featureCounts / htseq):
  - No new system dependency (pysam + stdlib + pandas)
  - CB/UB-aware dedup in one pass
  - Instant via region fetch (only HPV reads touched)

Inputs:
  --bam        Cell Ranger possorted_genome_bam.bam (with .bai)
  --gtf        chrHPV* GTF (e.g. assets/hpv_genes.gtf)
  --sample-id  Sample identifier copied into output rows
  --out        Output path (tab-separated if it ends in .tsv, else CSV)
  --min-mapq   Minimum MAPQ (default 10)
  --feature-type  GTF feature to count over (default "exon")
  --barcodes   Optional called-cells barcodes.tsv.gz; when given, count only
               those barcodes (called cells) and ignore ambient/empty-droplet
               whitelist barcodes that still carry CB tags in the BAM.
  --strand     {auto,forward,reverse,both}, default auto. Strandedness is a
               library property and FLIPS between 10x 3' and 5' chemistries
               (the cohort is mixed). All 8 HPV strains' genes are (+)-strand.
                 forward = keep SENSE reads for 10x 3' GEX = skip is_reverse.
                           (3' Read 2 is from the coding strand; a (+)-gene
                           sense read aligns forward, is_reverse==False.)
                 reverse = keep SENSE reads for 10x 5' GEX = skip NOT is_reverse.
                           (5' Read 2 is from the first/complementary strand; a
                           (+)-gene sense read is reverse-complemented in the
                           BAM, is_reverse==True — the OPPOSITE of 3'.)
                 both    = no strand filtering.
                 auto    = empirically detect per sample over HPV reads, then
                           apply forward or reverse; fall back to both when the
                           evidence is insufficient (< MIN_READS) or ambiguous
                           (dominance < RATIO). A global single-direction filter
                           would SILENTLY ZERO the 5' samples, so we detect.
  --on-contig-mismatch  {warn,error}, default error. error = exit non-zero if
               any expected chrHPV* GTF contig is absent from the BAM header.

Output CSV columns:
  sample_id, cell_barcode, gene_id, gene_name, hpv_type, umi_count

Notes:
  - Reads missing CB or UB tags are skipped.
  - Secondary, supplementary, unmapped, duplicate, QC-fail reads are skipped.
  - Reads with MAPQ < --min-mapq are skipped.
  - Overlap is exon-aware: each read block is tested against actual per-exon
    intervals (not a collapsed gene span), so a read landing inside a spliced
    gene's intron does not over-credit that gene. Credits are deduped by
    gene_id, so a multi-exon gene hit in several exons is a single credit.

Why --min-mapq default is 10:
  Cell Ranger aligns with STAR, which emits MAPQ 255 for a uniquely-mapped read
  and <=3 (typically 0/1/3) for multi-mappers. The 8 HPV strains share strong
  ORF homology (e.g. E6/E7 across HR-HPV), so a read from one strain can
  multi-map to several chrHPV* contigs and get a low MAPQ. A threshold of >=10
  keeps only uniquely-mapped reads (255) and discards every STAR multimapper
  band (<=3), which is exactly what we want to avoid cross-strain homology
  mismapping inflating the wrong strain. 10 sits safely between the two STAR
  bands; lowering it toward 0 would re-admit ambiguous cross-strain reads.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pysam


# One record per EXON, tagged with its gene_id so credits dedupe by gene_id.
# (exon_start, exon_end, gene_id, gene_name, hpv_type)
GeneRec = Tuple[int, int, str, str, str]


# --- Strand auto-detect thresholds ---
# SENSE predicate for (+)-strand HPV genes:
#   10x 3' GEX  -> SENSE read has is_reverse == False  ("forward")
#   10x 5' GEX  -> SENSE read has is_reverse == True   ("reverse") — the OPPOSITE
# Dominance RATIO = 0.75; MIN_READS = 50, high enough that
# dominance is not noise-driven, low enough not to starve weak positives (which
# fall back to 'both' anyway, never to a one-directional filter that could zero
# the sample).
STRAND_MIN_READS = 50
STRAND_DOMINANCE_RATIO = 0.75


def _read_is_sense_skip(read: pysam.AlignedSegment, direction: str) -> bool:
    """Return True if `read` must be SKIPPED under the resolved strand direction.

    direction is one of 'forward', 'reverse', 'both' (never 'auto' — auto is
    resolved to one of these before counting).
      forward -> keep SENSE for 10x 3'  -> skip antisense (is_reverse == True)
      reverse -> keep SENSE for 10x 5'  -> skip the 3'-sense (is_reverse == False)
      both    -> never skip on strand
    """
    if direction == "forward":
        return read.is_reverse
    if direction == "reverse":
        return not read.is_reverse
    return False


_ATTR_RE = re.compile(r'(\w+)\s+"([^"]*)"')


def parse_attrs(field: str) -> Dict[str, str]:
    return {k: v for k, v in _ATTR_RE.findall(field)}


def load_gtf(
    gtf_path: Path, feature_type: str
) -> Dict[str, Tuple[List[int], List[GeneRec]]]:
    """Return {contig: (sorted_exon_starts, exon records sorted by start)}.

    Exon-aware: each feature of `feature_type` becomes its own interval
    record, TAGGED with its gene_id. We deliberately do NOT collapse a gene to
    its outer (min start, max end) span, because that swallows the intron of a
    spliced gene and over-credits it for reads that actually sit in a neighbor's
    exon inside that intron (as for HPV16 E1^E4 / E6* / E8^E2). Multiple
    exons of the same gene are still grouped at assignment time by gene_id via
    the caller's hit_by_gid dedup, so a multi-exon gene hit in several exons is
    a single credit.
    """
    by_contig: Dict[str, List[GeneRec]] = defaultdict(list)
    with open(gtf_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            contig, _src, ftype, start, end, _score, _strand, _frame, attrs = parts[:9]
            if not contig.startswith("chrHPV"):
                continue
            if ftype != feature_type:
                continue
            a = parse_attrs(attrs)
            gid = a.get("gene_id")
            if not gid:
                continue
            gname = a.get("gene_name", gid)
            s = int(start) - 1  # GTF 1-based inclusive -> 0-based half-open
            e = int(end)
            hpv_type = contig.replace("chr", "")  # e.g. chrHPV16 -> HPV16
            by_contig[contig].append((s, e, gid, gname, hpv_type))

    out: Dict[str, Tuple[List[int], List[GeneRec]]] = {}
    for contig, recs in by_contig.items():
        recs.sort(key=lambda r: r[0])
        starts = [r[0] for r in recs]
        out[contig] = (starts, recs)
    return out


def overlapping_genes(
    starts: List[int], recs: List[GeneRec], r_start: int, r_end: int
) -> List[GeneRec]:
    """Return all exon records whose interval overlaps [r_start, r_end).

    Pure geometry on per-exon intervals: an exon overlaps when
    exon_start < r_end and exon_end > r_start. Works for arbitrarily small
    exons (e.g. HPV16 E6* exon2 is 9bp). The caller dedupes by gene_id.
    """
    # Exons with start < r_end are candidates; among those, keep end > r_start.
    idx = bisect.bisect_left(starts, r_end)
    hits: List[GeneRec] = []
    for i in range(idx):
        g = recs[i]
        if g[1] > r_start:
            hits.append(g)
    return hits


def load_barcode_whitelist(path: Path) -> Set[str]:
    """Load a Cell Ranger barcodes.tsv(.gz) into a set of called-cell barcodes.

    Stores each barcode both as-is and stripped of a trailing '-<digits>' GEM
    suffix, so a BAM CB tag matches whether or not it carries the GEM-well
    suffix (robustness)."""
    wl: Set[str] = set()
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            bc = line.strip()
            if not bc:
                continue
            wl.add(bc)
            wl.add(_strip_gem_suffix(bc))
    return wl


_GEM_SUFFIX_RE = re.compile(r"-\d+$")


def _strip_gem_suffix(bc: str) -> str:
    return _GEM_SUFFIX_RE.sub("", bc)


def _barcode_in_whitelist(cb: str, wl: Set[str]) -> bool:
    return cb in wl or _strip_gem_suffix(cb) in wl


def tag_or_none(read: pysam.AlignedSegment, tag: str) -> str | None:
    try:
        return read.get_tag(tag)
    except KeyError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Overlap-aware HPV per-gene UMI quantifier (CB/UB-aware).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--bam", required=True, type=Path, help="Input BAM (indexed)")
    ap.add_argument("--gtf", required=True, type=Path, help="HPV gene GTF")
    ap.add_argument("--sample-id", required=True, help="Sample ID for output")
    ap.add_argument("--out", required=True, type=Path, help="Output path: tab-separated if it ends in .tsv, else comma-separated")
    ap.add_argument("--min-mapq", type=int, default=10, help="Minimum MAPQ")
    ap.add_argument(
        "--feature-type",
        default="exon",
        choices=["exon", "CDS", "gene", "transcript"],
        help="GTF feature_type to derive gene intervals from",
    )
    ap.add_argument(
        "--barcodes",
        type=Path,
        default=None,
        help="Optional called-cells barcodes.tsv.gz; count only these barcodes",
    )
    ap.add_argument(
        "--strand",
        choices=["auto", "forward", "reverse", "both"],
        default="auto",
        help="auto (default) = empirically detect per sample over HPV reads, "
        "then apply forward/reverse; fall back to both when evidence is "
        "insufficient or ambiguous. forward = keep 10x 3' SENSE (skip "
        "is_reverse). reverse = keep 10x 5' SENSE (skip NOT is_reverse) — the "
        "OPPOSITE of forward, for 5' chemistry. both = no strand filter "
        "Strandedness flips between 3' and 5' chemistries, so a global "
        "single-direction filter would silently zero the 5' samples.",
    )
    ap.add_argument(
        "--on-contig-mismatch",
        choices=["warn", "error"],
        default="error",
        help="error = exit non-zero if any expected chrHPV* GTF contig is "
        "absent from the BAM header (silent zero-count guard); warn = log and "
        "continue.",
    )
    args = ap.parse_args()

    if not args.bam.exists():
        print(f"ERROR: BAM not found: {args.bam}", file=sys.stderr)
        return 2
    if not args.gtf.exists():
        print(f"ERROR: GTF not found: {args.gtf}", file=sys.stderr)
        return 2

    contig_index = load_gtf(args.gtf, args.feature_type)
    if not contig_index:
        print(
            f"WARNING: no chrHPV* features of type={args.feature_type} in {args.gtf}",
            file=sys.stderr,
        )

    whitelist: Optional[Set[str]] = None
    if args.barcodes is not None:
        if not args.barcodes.exists():
            print(f"ERROR: barcodes file not found: {args.barcodes}", file=sys.stderr)
            return 2
        whitelist = load_barcode_whitelist(args.barcodes)
        print(
            f"[quantify_hpv_genes] barcode whitelist loaded: called_cells="
            f"{len(whitelist)} (incl. suffix variants) from {args.barcodes}",
            file=sys.stderr,
        )

    # (cell_barcode, gene_id) -> set of UMIs
    umi_sets: Dict[Tuple[str, str], set] = defaultdict(set)
    # gene_id -> (gene_name, hpv_type) for output
    gene_meta: Dict[str, Tuple[str, str]] = {}

    skipped_antisense = 0
    skipped_ambient = 0
    with pysam.AlignmentFile(str(args.bam), "rb") as bam:
        bam_contigs = set(bam.references)
        missing_contigs = [c for c in contig_index if c not in bam_contigs]
        if missing_contigs:
            msg = (
                "expected chrHPV* GTF contig(s) absent from BAM header: "
                f"missing_contigs={sorted(missing_contigs)}"
            )
            if args.on_contig_mismatch == "error":
                print(
                    f"ERROR: {msg}. A reference/BAM mismatch would silently "
                    "produce zero HPV counts that look like a true negative. "
                    "Re-run with --on-contig-mismatch warn to override.",
                    file=sys.stderr,
                )
                return 3
            print(f"WARNING: {msg}; skipping those contigs", file=sys.stderr)

        for g in (rec for _starts, recs in contig_index.values() for rec in recs):
            gene_meta[g[2]] = (g[3], g[4])

        present_contigs = [c for c in contig_index if c in bam_contigs]

        def iter_hpv_reads():
            """Yield (read, cb, ub, hit_by_gid) for every read that passes ALL
            the counting filters (mapped/primary, not dup/qcfail, mapq>=min,
            has CB+UB, whitelist if given) AND overlaps >=1 HPV gene exon.

            This is the SINGLE source of truth for "an informative HPV read", so
            the strand-detection pass and the counting pass see exactly the same
            read population (strand detection runs over the same filters used for
            counting). It does NOT apply any strand filter — callers
            decide that, so detection can tally both orientations.
            """
            for contig in present_contigs:
                starts, recs = contig_index[contig]
                for read in bam.fetch(contig=contig):
                    if read.is_unmapped or read.is_secondary or read.is_supplementary:
                        continue
                    if read.is_duplicate or read.is_qcfail:
                        continue
                    if read.mapping_quality < args.min_mapq:
                        continue
                    cb = tag_or_none(read, "CB")
                    ub = tag_or_none(read, "UB")
                    if not cb or not ub:
                        continue
                    if whitelist is not None and not _barcode_in_whitelist(cb, whitelist):
                        nonlocal_skip["ambient"] += 1
                        continue
                    # Block-based overlap: get_blocks() returns aligned segments
                    # only (introns/splice gaps excluded), so a gapped read
                    # across a splice junction can't over-credit a gene sitting
                    # inside the gap. Union genes across blocks, deduped by
                    # gene_id so a read touching one gene in two blocks is a
                    # single hit.
                    blocks = read.get_blocks()
                    if not blocks:
                        continue
                    hit_by_gid: Dict[str, GeneRec] = {}
                    for b_start, b_end in blocks:
                        for g in overlapping_genes(starts, recs, b_start, b_end):
                            hit_by_gid[g[2]] = g
                    if not hit_by_gid:
                        continue
                    yield read, cb, ub, hit_by_gid

        # The ambient-skip counter is shared across the detection + counting
        # passes; detection would double-count it, so we only count it once
        # (during the single counting pass) by zeroing it before that pass.
        nonlocal_skip = {"ambient": 0}

        # ---- Detection pass (auto only): one strand decision per sample. ----
        # Strandedness is a library property, so we tally fwd vs rev across ALL
        # HPV contigs and decide once. HPV reads are few, so a second pass is
        # negligible. We deliberately decide at the sample level (not per gene):
        # per-gene calls are dominated by PCR/RT noise; averaging over all HPV
        # genes is robust.
        if args.strand == "auto":
            fwd = rev = 0
            for read, _cb, _ub, _hits in iter_hpv_reads():
                if read.is_reverse:
                    rev += 1
                else:
                    fwd += 1
            total = fwd + rev
            if total < STRAND_MIN_READS:
                resolved = "both"
            elif fwd / total >= STRAND_DOMINANCE_RATIO:
                resolved = "forward"
            elif rev / total >= STRAND_DOMINANCE_RATIO:
                resolved = "reverse"
            else:
                resolved = "both"
            print(
                f"[strand] sample={args.sample_id} mode=auto resolved={resolved} "
                f"fwd={fwd} rev={rev} total={total} "
                f"min_reads={STRAND_MIN_READS} ratio={STRAND_DOMINANCE_RATIO}",
                file=sys.stderr,
            )
        else:
            resolved = args.strand

        # ---- Counting pass: apply the resolved direction. ----
        nonlocal_skip["ambient"] = 0  # count ambient skips once, here only.
        for read, cb, ub, hit_by_gid in iter_hpv_reads():
            if _read_is_sense_skip(read, resolved):
                skipped_antisense += 1
                continue
            for g in hit_by_gid.values():
                umi_sets[(cb, g[2])].add(ub)
        skipped_ambient = nonlocal_skip["ambient"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    # <name>.tsv is tab-separated, anything else (workflows/upstream.nf writes <sample>_hpv_quant.csv) comma-separated.
    delimiter = "\t" if args.out.suffix == ".tsv" else ","
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh, delimiter=delimiter, lineterminator="\n")
        w.writerow(
            ["sample_id", "cell_barcode", "gene_id", "gene_name", "hpv_type", "umi_count"]
        )
        for (cb, gid), umis in sorted(umi_sets.items()):
            gname, hpv_type = gene_meta.get(gid, (gid, ""))
            w.writerow([args.sample_id, cb, gid, gname, hpv_type, len(umis)])

    print(
        f"[quantify_hpv_genes] sample={args.sample_id} cells={len({k[0] for k in umi_sets})} "
        f"gene_rows={len(umi_sets)} contigs={len(contig_index)} "
        f"strand_mode={args.strand} strand_resolved={resolved} "
        f"skipped_strand_reads={skipped_antisense} "
        f"barcode_filter={'on' if whitelist is not None else 'off'} "
        f"skipped_ambient_reads={skipped_ambient}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
