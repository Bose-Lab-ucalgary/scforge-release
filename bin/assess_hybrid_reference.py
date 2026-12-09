#!/usr/bin/env python3
"""Automated post-build assessment of a hybrid Human+HPV Cell Ranger reference.

Runs the reference assessment on every build
and fails loudly when a check fails. Emits a Markdown report and exits non-zero if
any critical check fails.

Checks (HPV contigs):
  * present in genome.fa, genes.gtf and star/chrName.txt (consistency)
  * every CDS first codon is ATG, modulo the expected spliced-exon / E6*
    baseline (<=3 non-ATG per type) — catches wrong-sequence / drift bugs
  * gene_biotype on every HPV record
  * no '*' or '^' in any HPV gene_id
  * (if star/geneInfo.tab present) no HPV gene typed 'MissingGeneType'
"""
from __future__ import annotations

import argparse
import gzip
import pathlib
import re
import sys
from typing import Dict, List, Set

_ATG_BASELINE = 3  # E6* (GTG) + spliced E1^E4 / E8^E2 second exons


def read_fasta_str(text: str) -> Dict[str, str]:
    seqs: Dict[str, str] = {}
    name = None
    buf: List[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if name is not None:
                seqs[name] = "".join(buf)
            name = line[1:].split()[0]
            buf = []
        elif name is not None:
            buf.append(line.strip())
    if name is not None:
        seqs[name] = "".join(buf)
    return seqs


def read_fasta(path: pathlib.Path) -> Dict[str, str]:
    return read_fasta_str(path.read_text())


def _read_maybe_gz(path: pathlib.Path) -> str:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt") as fh:
            return fh.read()
    return path.read_text()


def scan_fasta(path: pathlib.Path, keep) -> tuple:
    """Stream a (possibly 3 GB) FASTA: return (all contig names, {name: seq} for ``keep``)."""
    keep = set(keep)
    names: Set[str] = set()
    seqs: Dict[str, str] = {}
    cur = None
    buf: List[str] = []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if cur in keep:
                    seqs[cur] = "".join(buf)
                cur = line[1:].split()[0]
                names.add(cur)
                buf = []
            elif cur in keep:
                buf.append(line.strip())
    if cur in keep:
        seqs[cur] = "".join(buf)
    return names, seqs


def scan_gtf(path: pathlib.Path, hpv_contigs) -> tuple:
    """Stream a (possibly gzipped, ~2 GB) GTF: return (all contigs, text of the HPV records)."""
    hpv = set(hpv_contigs)
    contigs: Set[str] = set()
    keep: List[str] = []
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            cols = line.split("\t", 9)
            if len(cols) < 9:
                continue
            contigs.add(cols[0])
            if cols[0] in hpv:
                keep.append(line if line.endswith("\n") else line + "\n")
    return contigs, "".join(keep)


def _hpv_lines(gtf_text: str, hpv_contigs):
    hpv = set(hpv_contigs)
    for line in gtf_text.splitlines():
        if not line or line.startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) >= 9 and cols[0] in hpv:
            yield cols


def contigs_from_gtf(gtf_text: str) -> Set[str]:
    return {
        line.split("\t")[0]
        for line in gtf_text.splitlines()
        if line and not line.startswith("#") and len(line.split("\t")) >= 9
    }


def check_atg(seqs: Dict[str, str], gtf_text: str, hpv_contigs) -> Dict[str, dict]:
    out: Dict[str, dict] = {c: {"ok": 0, "non_atg": 0, "bad": []} for c in hpv_contigs}
    for cols in _hpv_lines(gtf_text, hpv_contigs):
        if cols[2] != "CDS" or cols[6] != "+":
            continue
        contig = cols[0]
        start = int(cols[3])
        seq = seqs.get(contig, "")
        codon = seq[start - 1:start + 2].upper()
        if codon == "ATG":
            out[contig]["ok"] += 1
        else:
            out[contig]["non_atg"] += 1
            out[contig]["bad"].append(f"{start}:{codon}")
    return out


def check_biotype(gtf_text: str, hpv_contigs) -> int:
    return sum(1 for cols in _hpv_lines(gtf_text, hpv_contigs) if "gene_biotype" not in cols[8])


def check_clean_gene_ids(gtf_text: str, hpv_contigs) -> List[str]:
    bad = []
    for cols in _hpv_lines(gtf_text, hpv_contigs):
        m = re.search(r'gene_id "([^"]+)"', cols[8])
        if m and re.search(r"[*^%]", m.group(1)):
            bad.append(m.group(1))
    return sorted(set(bad))


def contigs_consistent(fasta_set: Set[str], gtf_set: Set[str], star_set: Set[str]) -> bool:
    # every GTF contig must exist in the FASTA, and FASTA and STAR must agree.
    return gtf_set.issubset(fasta_set) and fasta_set == star_set


def check_missing_genetype(geneinfo_path: pathlib.Path, hpv_contigs) -> int:
    """star/geneInfo.tab lists gene_id/name/type; count HPV genes typed Missing."""
    if not geneinfo_path.exists():
        return -1  # not available
    n = 0
    prefixes = tuple(c.replace("chr", "") for c in hpv_contigs)
    for line in geneinfo_path.read_text().splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) >= 3 and "MissingGeneType" in parts[2]:
            gid = parts[0]
            if any(p in gid for p in prefixes) or gid.startswith("HPV"):
                n += 1
    return n


def build_report(reference_dir: str, hpv_contigs: List[str]):
    ref = pathlib.Path(reference_dir)
    genome = ref / "fasta" / "genome.fa"
    gtf = ref / "genes" / "genes.gtf.gz"
    if not gtf.exists():
        gtf = ref / "genes" / "genes.gtf"
    chrname = ref / "star" / "chrName.txt"
    geneinfo = ref / "star" / "geneInfo.tab"

    # Stream the files: the human base is ~3 GB of FASTA and ~2 GB of GTF, and only
    # the HPV contigs/records are needed beyond the contig names.
    fasta_set, seqs = scan_fasta(genome, hpv_contigs)
    gtf_set, gtf_text = scan_gtf(gtf, hpv_contigs)
    star_available = chrname.exists()
    star_set = set(chrname.read_text().split()) if star_available else fasta_set

    present = [c for c in hpv_contigs if c in fasta_set]
    missing = [c for c in hpv_contigs if c not in fasta_set]
    consistent = contigs_consistent(fasta_set, gtf_set, star_set)
    unannotated = [c for c in present if c not in gtf_set]
    atg = check_atg(seqs, gtf_text, hpv_contigs)
    biotype_missing = check_biotype(gtf_text, hpv_contigs)
    dirty_ids = check_clean_gene_ids(gtf_text, hpv_contigs)
    missing_genetype = check_missing_genetype(geneinfo, hpv_contigs)

    atg_ok = all(v["non_atg"] <= _ATG_BASELINE for v in atg.values())
    ok = (
        not missing
        and not unannotated
        and consistent
        and atg_ok
        and biotype_missing == 0
        and not dirty_ids
        and missing_genetype <= 0
    )

    lines = ["# Hybrid Human+HPV Reference — Automated Assessment", ""]
    lines.append(f"- Reference: `{reference_dir}`")
    lines.append(f"- HPV contigs expected: {len(hpv_contigs)} | present: {len(present)}"
                 + (f" | **MISSING: {', '.join(missing)}**" if missing else ""))
    lines.append(f"- HPV contigs with no GTF record: {', '.join(unannotated) if unannotated else 'none'}"
                 + ("  **FAIL**" if unannotated else ""))
    lines.append(f"- Contig consistency (FASTA/GTF/STAR): {'PASS' if consistent else '**FAIL**'}"
                 + ("" if star_available else " (star/chrName.txt not available: FASTA and GTF compared)"))
    lines.append(f"- gene_biotype missing on HPV records: {biotype_missing}"
                 + ("" if biotype_missing == 0 else "  **FAIL**"))
    lines.append(f"- HPV gene_id with special chars (*/^/%): {dirty_ids or 'none'}")
    gi = {-1: "n/a (no geneInfo.tab)", 0: "0"}.get(missing_genetype, f"**{missing_genetype} FAIL**")
    lines.append(f"- HPV genes typed MissingGeneType: {gi}")
    lines.append("")
    lines.append("## Per-type CDS start-codon (ATG) check")
    lines.append("| contig | ATG ok | non-ATG | non-ATG positions |")
    lines.append("|---|---|---|---|")
    for c in hpv_contigs:
        v = atg.get(c, {"ok": 0, "non_atg": 0, "bad": []})
        flag = "" if v["non_atg"] <= _ATG_BASELINE else " ⚠"
        lines.append(f"| {c} | {v['ok']} | {v['non_atg']}{flag} | {' '.join(v['bad'])} |")
    lines.append("")
    lines.append(f"## VERDICT: {'PASS ✅' if ok else 'FAIL ❌'}")
    return "\n".join(lines) + "\n", ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, help="Built Cell Ranger reference directory")
    ap.add_argument("--hpv-contigs", required=True, help="Comma-separated HPV contig names")
    ap.add_argument("--output", required=True, help="Markdown report path")
    args = ap.parse_args()

    hpv = [c.strip() for c in args.hpv_contigs.split(",") if c.strip()]
    report, ok = build_report(args.reference, hpv)
    pathlib.Path(args.output).write_text(report)
    sys.stdout.write(report)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
